# runner-job: pC3_dpo_pairs
# runner-gpu: A100
# source: tools/build_pillar_c.py（tools の builder が生成。編集しない）

# ===== runner prelude: runner.ipynb から子プロセスで実行するための準備（編集不要） =====
import os as _runner_os
try:
    from google.colab import drive as _runner_drive
    if _runner_os.path.isdir("/content/drive/MyDrive"):
        _runner_drive.mount = lambda *args, **kwargs: None   # Drive は runner がマウント済み
except ImportError:
    pass
try:
    from google.colab import userdata as _runner_userdata

    def _runner_userdata_get(name):
        # シークレットは runner が環境変数で渡す（ノートブックの許可は runner の1冊だけ）
        if name in _runner_os.environ:
            return _runner_os.environ[name]
        raise KeyError("runner から環境変数 %s が渡されていない" % name)

    _runner_userdata.get = _runner_userdata_get
except ImportError:
    pass

# %% [markdown]
# # Pillar C3: On-policy DPO 誤答ペア収集（runner ジョブ）
#
# 最新の Full SFT モデル（`reader_fullsft_*/merged_model`）を vLLM で起動し、
# SFT 未使用の `pC1_reader_data_v1/dpo_pool.jsonl`（2,500問）に対して 1回 greedy + 3回 T=0.7 でサンプリングする。
# モデル自身の実際の誤答（答え正解だが chunk 誤り / 境界ずれ / 正解チャンク内別語）を rejected、
# 参照正解 JSON を chosen とする DPO ペアを `LLM講座最終コンペ_sft/dpo_pairs_v1/` に保存する（Q&A #58 準拠）。

# %% [cell] pC3-01
# [pC3 dpo_pairs]
import contextlib, gc, glob, importlib, json, os, shutil, time, types
from pathlib import Path
try:
    from google.colab import drive, userdata
    drive.mount("/content/drive", force_remount=False)
    try:
        os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
    except Exception:
        pass
except ImportError:
    pass

_SD = {"__name__": "sft_full_and_dpo"}
exec(compile('"""Full SFT / High-Rank LoRA helpers, On-policy DPO pair selection, and cached-ref DPO+NLL loss (Pillar C).\n\nDesign highlights:\n  * Supports both Full Parameter SFT (language_model layers only, visual frozen) and High-Rank LoRA.\n  * On-policy DPO pair builder prioritizes the highest-value errors of the 0.8B reader:\n      1. Right answer string, wrong chunk_id (directly targets partial-credit chunk accuracy)\n      2. Boundary mismatch (char_f1 >= 0.4, EM = False)\n      3. Right evidence chunk chosen, wrong span extracted\n      4. Wrong chunk / invalid JSON\n  * Reference log-probs are precomputed ONCE before DPO training and cached as scalar floats per pair,\n    halving GPU memory and removing all dependency on external `trl` versions (rule 6.4, Q&A #58).\n\nPure Python + lazy PyTorch imports.\n"""\nimport hashlib\nimport json\nimport unicodedata\nfrom collections import Counter\nfrom pathlib import Path\n\nDPO_PAIRS_POLICY = "pillarC_dpo_pairs_v1"\nFULLSFT_POLICY = "pillarC_reader_fullsft_v1"\nDPO_MODEL_POLICY = "pillarC_reader_dpo_v1"\n\n\ndef norm(text):\n    return "".join(unicodedata.normalize("NFKC", text or "").casefold().split())\n\n\ndef char_f1(pred, gold):\n    p, g = norm(pred), norm(gold)\n    if not p or not g:\n        return float(p == g)\n    ov = sum((Counter(p) & Counter(g)).values())\n    return 2.0 * ov / (len(p) + len(g))\n\n\ndef parse_reader_json(raw, allowed_ids):\n    """Returns (valid_schema, answer_str, chunk_id_or_none)."""\n    try:\n        obj = json.loads(raw)\n    except (ValueError, TypeError):\n        return False, "", None\n    if not isinstance(obj, dict) or set(obj) != {"answer", "chunk_id"}:\n        return False, "", None\n    ans = obj.get("answer")\n    cid = obj.get("chunk_id")\n    if not isinstance(ans, str):\n        return False, "", None\n    if cid is not None and (type(cid) is not int or cid not in allowed_ids):\n        return False, ans, None\n    return True, ans, cid\n\n\ndef classify_sample(raw, row):\n    """Classifies one model output against row\'s ground truth. Returns (is_correct, priority, category)."""\n    allowed = {c["chunk_id"] for c in row["contexts"]}\n    valid, ans, cid = parse_reader_json(raw, allowed)\n    gold_ans = row["target"]["answer"]\n    gold_cid = row["target"]["chunk_id"]\n    gold_chunk_ids = set(row.get("valid_target_chunks") or [gold_cid])\n\n    em = bool(norm(ans)) and norm(ans) == norm(gold_ans)\n    cid_ok = cid in gold_chunk_ids\n    if valid and em and cid_ok:\n        return True, 99, "correct"\n    if not valid:\n        return False, 4, "invalid_json"\n    if em and not cid_ok:\n        return False, 1, "right_answer_wrong_chunk"\n    f1 = char_f1(ans, gold_ans)\n    if f1 >= 0.4:\n        return False, 2, "boundary_mismatch"\n    if cid_ok:\n        return False, 3, "right_chunk_wrong_span"\n    return False, 4, "wrong_chunk_and_answer"\n\n\ndef select_dpo_pairs(rows, samples_by_qid, max_pairs=None):\n    """Builds On-policy DPO (chosen, rejected) pairs from sampled SFT model outputs.\n\n    rows:           list of teacher-format rows {q_id, source, question, contexts, target, ...}\n    samples_by_qid: {q_id: [raw_json_str, ...]} (e.g., 1 greedy + 3 T=0.7 samples)\n    Returns (pairs, stats_dict).\n    """\n    pairs = []\n    stats = Counter()\n    for row in rows:\n        qid = row["q_id"]\n        samples = samples_by_qid.get(qid) or []\n        if not samples:\n            stats["skip_no_samples"] += 1\n            continue\n        gold_json = json.dumps({"answer": row["target"]["answer"], "chunk_id": row["target"]["chunk_id"]},\n                               ensure_ascii=False, separators=(",", ":"))\n        wrongs = []\n        seen_raw = set()\n        for raw in samples:\n            r = (raw or "").strip()\n            if not r or r in seen_raw:\n                continue\n            seen_raw.add(r)\n            ok, prio, cat = classify_sample(r, row)\n            if not ok and r != gold_json:\n                wrongs.append((prio, cat, r))\n        if not wrongs:\n            stats["skip_all_correct"] += 1\n            continue\n        wrongs.sort(key=lambda x: x[0])\n        _, best_cat, rejected_json = wrongs[0]\n        pairs.append({\n            "q_id": qid,\n            "source": row.get("source", "unknown"),\n            "question": row["question"],\n            "contexts": row["contexts"],\n            "chosen": gold_json,\n            "rejected": rejected_json,\n            "reject_category": best_cat,\n        })\n        stats["kept_" + best_cat] += 1\n        if max_pairs is not None and len(pairs) >= max_pairs:\n            break\n    stats["total_pairs"] = len(pairs)\n    return pairs, dict(stats)\n\n\ndef sequence_completion_logprob(model, input_ids, attention_mask, prompt_len):\n    """Sum of log-probabilities over assistant completion tokens using logits_to_keep (memory-efficient)."""\n    import torch\n    import torch.nn.functional as F\n    start = max(0, int(prompt_len) - 1)\n    seq_len = input_ids.shape[1]\n    keep = seq_len - start\n    if keep <= 1:\n        raise ValueError("Completion has zero supervised tokens")\n    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, logits_to_keep=keep)\n    logits = outputs.logits[:, :-1, :].float()\n    targets = input_ids[:, start + 1:]\n    mask = attention_mask[:, start + 1:].float()\n    log_probs = F.log_softmax(logits, dim=-1)\n    token_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1) * mask\n    n_tok = mask.sum(dim=-1).clamp(min=1.0)\n    return token_lp.sum(dim=-1), token_lp.sum(dim=-1) / n_tok\n\n\ndef dpo_nll_loss(pi_w_sum, pi_l_sum, pi_w_mean, ref_w_sum, ref_l_sum, beta=0.1, lambda_nll=0.2):\n    """Standard DPO loss + RPO/NLL stabilizer on chosen completion to prevent format drift."""\n    import torch.nn.functional as F\n    margin = beta * ((pi_w_sum - ref_w_sum) - (pi_l_sum - ref_l_sum))\n    dpo = -F.logsigmoid(margin).mean()\n    nll = (-pi_w_mean).mean()\n    return dpo + float(lambda_nll) * nll, float(margin.mean().detach()), float((margin > 0).float().mean().detach())\n\n\ndef save_dpo_pairs(outdir, pairs, cfg, extra=None):\n    outdir = Path(outdir)\n    outdir.mkdir(parents=True, exist_ok=False)\n    path = outdir / "pairs.jsonl"\n    with path.open("w", encoding="utf-8") as f:\n        for p in pairs:\n            f.write(json.dumps(p, ensure_ascii=False) + "\\n")\n    manifest = {\n        "schema_version": "dpo_pairs_v1",\n        "policy": DPO_PAIRS_POLICY,\n        "config": cfg,\n        "n": len(pairs),\n        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),\n        "by_category": dict(Counter(p["reject_category"] for p in pairs)),\n        "by_source": dict(Counter(p["source"] for p in pairs)),\n        **(extra or {}),\n    }\n    (outdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")\n    return manifest\n\n\ndef load_dpo_pairs(dataset_dir):\n    root = Path(dataset_dir)\n    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))\n    if manifest.get("policy") != DPO_PAIRS_POLICY:\n        raise ValueError("Unexpected DPO pairs policy: %r" % (manifest.get("policy"),))\n    raw = (root / "pairs.jsonl").read_bytes()\n    if hashlib.sha256(raw).hexdigest() != manifest["sha256"]:\n        raise ValueError("SHA256 mismatch for DPO pairs")\n    pairs = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line]\n    assert len(pairs) == manifest["n"]\n    return pairs, manifest\n', "tools/sft_full_and_dpo.py", "exec"), _SD)
sd = types.SimpleNamespace(**_SD)

DRIVE_ROOT = "/content/drive/MyDrive"
WORK_DIR = Path(DRIVE_ROOT) / "LLM講座最終コンペ_sft"
DPO_POOL_PATH = WORK_DIR / "pC1_reader_data_v1" / "dpo_pool.jsonl"
OUT_DIR = WORK_DIR / "dpo_pairs_v1"
if OUT_DIR.exists():
    raise FileExistsError("保存先がすでにある（上書き防止）: " + str(OUT_DIR))

_models = sorted(glob.glob(str(WORK_DIR / "reader_fullsft_*" / "merged_model" / "sft_provenance.json")))
if not _models:
    raise FileNotFoundError("reader_fullsft_* が見つからない。先に pC2_reader_fullsft.py を実行すること")
MODEL_DIR = os.path.dirname(_models[-1])
print("[pC3] sampling model:", MODEL_DIR)


def _safe_open_keys(st_path):
    try:
        from safetensors import safe_open
        with safe_open(str(st_path), framework="pt") as f:
            return list(f.keys())
    except Exception:
        return None


def _copy_with_fsync(src, dst):
    tmp = str(dst) + ".writing"
    with open(src, "rb") as rf, open(tmp, "wb") as wf:
        shutil.copyfileobj(rf, wf, length=8 * 1024 * 1024)
        wf.flush()
        os.fsync(wf.fileno())
    os.replace(tmp, dst)


def _prepare_vllm_model_dir(model_dir):
    # Ensure model_dir on Drive is a valid Qwen3_5ForConditionalGeneration (recovering from checkpoint-* if needed),
    # and return a fast local SSD copy (/tmp/pc3_vllm_model) for vLLM to avoid FUSE.DRIVE mmap/cache bugs.
    model_dir = Path(model_dir)
    local_dir = Path("/tmp/pc3_vllm_model")
    if local_dir.exists():
        shutil.rmtree(local_dir)
    local_dir.mkdir(parents=True)

    cfg_path = model_dir / "config.json"
    st_path = model_dir / "model.safetensors"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    keys = _safe_open_keys(st_path) if st_path.is_file() else None
    is_valid_vlm = (
        "Qwen3_5ForConditionalGeneration" in (cfg.get("architectures") or [])
        and keys is not None
        and any(k.startswith("model.language_model.") for k in keys)
        and any(k.startswith("model.visual.") for k in keys)
    )
    if is_valid_vlm:
        print("[pC3] verified intact Qwen3_5ForConditionalGeneration (%d tensors); staging to local SSD..." % len(keys))
        for p in model_dir.iterdir():
            if p.is_file():
                shutil.copy2(str(p), str(local_dir / p.name))
        return str(local_dir)

    # Pick an intact source directory for the trained language weights (model_dir if readable, else latest checkpoint-*)
    src_dir = None
    if keys is not None and any(k.startswith("model.") for k in keys):
        src_dir = model_dir
    else:
        ckpt_root = model_dir.parent / "checkpoints"
        if ckpt_root.is_dir():
            ckpts = sorted(
                [p for p in ckpt_root.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")],
                key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
            )
            for ck in reversed(ckpts):
                ck_keys = _safe_open_keys(ck / "model.safetensors")
                if ck_keys is not None and any(k.startswith("model.") for k in ck_keys):
                    src_dir = ck
                    break
    if src_dir is None:
        raise RuntimeError("読み込み可能な学習済み重みが見つからない: " + str(model_dir))

    print("[pC3] wrapping %s -> Qwen3_5ForConditionalGeneration on local SSD (~20s)..." % src_dir)
    import torch
    from transformers import AutoModelForCausalLM, Qwen3_5ForConditionalGeneration
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        "Qwen/Qwen3.5-0.8B", revision="2fc06364715b967f1860aea9cf38778875588b17",
        dtype=torch.bfloat16, low_cpu_mem_usage=True,
    )
    text = AutoModelForCausalLM.from_pretrained(str(src_dir), dtype=torch.bfloat16, low_cpu_mem_usage=True)
    text_sd = text.state_dict()
    base_sd = base.state_dict()
    mapped = {}
    for k, v in text_sd.items():
        dst = ("model.language_model." + k[len("model."):]) if k.startswith("model.") else k
        if dst not in base_sd:
            raise KeyError("unexpected text weight key: %s -> %s" % (k, dst))
        if base_sd[dst].shape != v.shape:
            raise ValueError("shape mismatch for %s: %s vs %s" % (dst, base_sd[dst].shape, v.shape))
        mapped[dst] = v.to(dtype=base_sd[dst].dtype)
    missing_text = [k for k in base_sd if k.startswith("model.language_model.") and k not in mapped]
    if missing_text:
        raise RuntimeError("missing language_model weights: %s" % (missing_text[:5],))
    for k, v in mapped.items():
        base_sd[k] = v
    base.load_state_dict(base_sd, strict=True)
    if getattr(base, "tie_weights", None):
        base.tie_weights()
    base.save_pretrained(local_dir, safe_serialization=True)
    n_transferred = len(mapped)
    del base, text, text_sd, base_sd, mapped
    gc.collect()

    # Copy tokenizer & provenance files into local_dir
    for keep_name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "sft_provenance.json"):
        for cand in (model_dir / keep_name, src_dir / keep_name):
            if cand.is_file():
                shutil.copy2(str(cand), str(local_dir / keep_name))
                break

    local_st = local_dir / "model.safetensors"
    local_keys = _safe_open_keys(local_st)
    if not local_keys:
        raise RuntimeError("local_dir の model.safetensors 検証に失敗")
    local_size = local_st.stat().st_size
    print("[pC3] local wrapped model verified: %d bytes, %d tensors (%d language transferred)"
          % (local_size, len(local_keys), n_transferred))

    # Persist verified model files back to Drive with fsync + atomic replace, then re-verify on Drive!
    for name in ("model.safetensors", "config.json", "generation_config.json"):
        sp = local_dir / name
        if sp.is_file():
            _copy_with_fsync(sp, model_dir / name)
    drive_keys = _safe_open_keys(model_dir / "model.safetensors")
    drive_size = (model_dir / "model.safetensors").stat().st_size
    if not drive_keys or drive_size != local_size:
        raise RuntimeError("Drive 書き戻し後の検証に失敗: size=%d vs %d" % (drive_size, local_size))
    print("[pC3] persisted & verified on Drive: %s (%d bytes, %d tensors)" % (model_dir, drive_size, len(drive_keys)))
    return str(local_dir)


VLLM_MODEL_DIR = _prepare_vllm_model_dir(MODEL_DIR)


def answer_prompt(question, contexts):
    context_text = "\n\n".join("[chunk_id=%d] %s\n%s" % (c["chunk_id"], c["title"], c["text"]) for c in contexts)
    return (
        "次の資料だけを根拠に質問に答えてください。資料から答えを確定できない場合は"
        "answer を「資料からは特定できません」、chunk_id を null としてください。\n"
        "回答の説明は含めず、JSONだけを返してください。キーは answer と chunk_id の2つです。"
        "answer は短い回答文字列、chunk_id は回答の根拠として最も直接的な資料の chunk_id(整数)を1つだけにしてください。\n"
        '形式: {"answer":"回答文字列","chunk_id":整数}\n\n'
        "資料:\n" + context_text + "\n\n質問: " + question
    )


def answer_schema(contexts):
    return {"type": "object",
            "properties": {"answer": {"type": "string"}, "chunk_id": {"enum": [c["chunk_id"] for c in contexts] + [None]}},
            "required": ["answer", "chunk_id"], "additionalProperties": False}


rows = [json.loads(l) for l in DPO_POOL_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
try:
    _m = importlib.import_module("vllm.utils.system_utils")
    if hasattr(_m, "suppress_stdout"):
        _m.suppress_stdout = contextlib.nullcontext
except ImportError:
    pass
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

t0 = time.time()
llm = LLM(model=VLLM_MODEL_DIR, revision=None, dtype="float16", max_model_len=8192,
          gpu_memory_utilization=0.45, enforce_eager=True, seed=42, limit_mm_per_prompt={"image": 0, "video": 0})
samples = {r["q_id"]: [] for r in rows}

for batch_start in range(0, len(rows), 40):
    batch = rows[batch_start:batch_start + 40]
    convs = [[{"role": "user", "content": answer_prompt(r["question"], r["contexts"])}] for r in batch]
    p_greedy = [SamplingParams(temperature=0.0, max_tokens=160, seed=42,
                               structured_outputs=StructuredOutputsParams(json=answer_schema(r["contexts"])))
                for r in batch]
    p_stoch = [SamplingParams(temperature=0.7, top_p=0.95, n=3, max_tokens=160, seed=42,
                              structured_outputs=StructuredOutputsParams(json=answer_schema(r["contexts"])))
               for r in batch]
    out_g = llm.chat(convs, p_greedy, use_tqdm=False, chat_template_kwargs={"enable_thinking": False})
    out_s = llm.chat(convs, p_stoch, use_tqdm=False, chat_template_kwargs={"enable_thinking": False})
    for r, og, os_ in zip(batch, out_g, out_s):
        samples[r["q_id"]].append(og.outputs[0].text)
        samples[r["q_id"]].extend(o.text for o in os_.outputs)
    if (batch_start + 40) % 400 == 0:
        print("[pC3] sampled %d / %d" % (min(batch_start + 40, len(rows)), len(rows)))

pairs, stats = sd.select_dpo_pairs(rows, samples)
manifest = sd.save_dpo_pairs(OUT_DIR, pairs, {"source_model": MODEL_DIR, "pool": str(DPO_POOL_PATH)},
                             extra={"select_stats": stats, "seconds": round(time.time() - t0)})
sd.load_dpo_pairs(OUT_DIR)
print("PC3_DPO_PAIRS_REPORT_BEGIN")
print(json.dumps(manifest, ensure_ascii=False, indent=1))
print("PC3_DPO_PAIRS_REPORT_END")
