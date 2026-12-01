# runner-job: pC4_dpo_train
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
# # Pillar C4: キャッシュ参照 DPO+NLL 学習＆マージ（runner ジョブ）
#
# `dpo_pairs_v1` を使い、最新の `reader_fullsft_*/merged_model` を基準に参照 log-prob を事前計算したあと、
# LoRA (r=16/α=32) で DPO+NLL（`beta=0.1, lambda_nll=0.2, lr=5e-6, 1 epoch`）を学習し、
# マージ済みモデルを `LLM講座最終コンペ_sft/reader_dpo_<RUN_ID>/merged_model` に保存する（ルール 6.4・Q&A #58 準拠）。

# %% [cell] pC4-01
# [pC4 dpo_train]
import gc, glob, importlib.metadata as _md, json, math, os, random, subprocess, sys, time, types
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

def _ensure_sft_pkgs():
    need = False
    for _n, _v in (("transformers", "5.13.1"), ("peft", "0.21.2"), ("accelerate", "1.12.0")):
        try:
            if _md.version(_n) != _v:
                need = True
        except _md.PackageNotFoundError:
            need = True
    if need:
        _c = Path("/tmp/sft_constraints.txt")
        _lines = ["torch==" + _md.version("torch")]
        try:
            _lines.append("torchvision==" + _md.version("torchvision"))
        except _md.PackageNotFoundError:
            pass
        _c.write_text("\n".join(_lines) + "\n")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-c", str(_c),
                        "transformers==5.13.1", "peft==0.21.2", "accelerate==1.12.0"], check=True)
    for _bad in ("torchcodec", "torchao"):
        try:
            _md.version(_bad)
            subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", _bad], check=True)
        except _md.PackageNotFoundError:
            pass

_ensure_sft_pkgs()

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration, get_cosine_schedule_with_warmup

try:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
except ImportError:
    pass

_SD = {"__name__": "sft_full_and_dpo"}
exec(compile('"""Full SFT / High-Rank LoRA helpers, On-policy DPO pair selection, and cached-ref DPO+NLL loss (Pillar C).\n\nDesign highlights:\n  * Supports both Full Parameter SFT (language_model layers only, visual frozen) and High-Rank LoRA.\n  * On-policy DPO pair builder prioritizes the highest-value errors of the 0.8B reader:\n      1. Right answer string, wrong chunk_id (directly targets partial-credit chunk accuracy)\n      2. Boundary mismatch (char_f1 >= 0.4, EM = False)\n      3. Right evidence chunk chosen, wrong span extracted\n      4. Wrong chunk / invalid JSON\n  * Reference log-probs are precomputed ONCE before DPO training and cached as scalar floats per pair,\n    halving GPU memory and removing all dependency on external `trl` versions (rule 6.4, Q&A #58).\n\nPure Python + lazy PyTorch imports.\n"""\nimport hashlib\nimport json\nimport unicodedata\nfrom collections import Counter\nfrom pathlib import Path\n\nDPO_PAIRS_POLICY = "pillarC_dpo_pairs_v1"\nFULLSFT_POLICY = "pillarC_reader_fullsft_v1"\nDPO_MODEL_POLICY = "pillarC_reader_dpo_v1"\n\n\ndef norm(text):\n    return "".join(unicodedata.normalize("NFKC", text or "").casefold().split())\n\n\ndef char_f1(pred, gold):\n    p, g = norm(pred), norm(gold)\n    if not p or not g:\n        return float(p == g)\n    ov = sum((Counter(p) & Counter(g)).values())\n    return 2.0 * ov / (len(p) + len(g))\n\n\ndef parse_reader_json(raw, allowed_ids):\n    """Returns (valid_schema, answer_str, chunk_id_or_none)."""\n    try:\n        obj = json.loads(raw)\n    except (ValueError, TypeError):\n        return False, "", None\n    if not isinstance(obj, dict) or set(obj) != {"answer", "chunk_id"}:\n        return False, "", None\n    ans = obj.get("answer")\n    cid = obj.get("chunk_id")\n    if not isinstance(ans, str):\n        return False, "", None\n    if cid is not None and (type(cid) is not int or cid not in allowed_ids):\n        return False, ans, None\n    return True, ans, cid\n\n\ndef classify_sample(raw, row):\n    """Classifies one model output against row\'s ground truth. Returns (is_correct, priority, category)."""\n    allowed = {c["chunk_id"] for c in row["contexts"]}\n    valid, ans, cid = parse_reader_json(raw, allowed)\n    gold_ans = row["target"]["answer"]\n    gold_cid = row["target"]["chunk_id"]\n    gold_chunk_ids = set(row.get("valid_target_chunks") or [gold_cid])\n\n    em = bool(norm(ans)) and norm(ans) == norm(gold_ans)\n    cid_ok = cid in gold_chunk_ids\n    if valid and em and cid_ok:\n        return True, 99, "correct"\n    if not valid:\n        return False, 4, "invalid_json"\n    if em and not cid_ok:\n        return False, 1, "right_answer_wrong_chunk"\n    f1 = char_f1(ans, gold_ans)\n    if f1 >= 0.4:\n        return False, 2, "boundary_mismatch"\n    if cid_ok:\n        return False, 3, "right_chunk_wrong_span"\n    return False, 4, "wrong_chunk_and_answer"\n\n\ndef select_dpo_pairs(rows, samples_by_qid, max_pairs=None):\n    """Builds On-policy DPO (chosen, rejected) pairs from sampled SFT model outputs.\n\n    rows:           list of teacher-format rows {q_id, source, question, contexts, target, ...}\n    samples_by_qid: {q_id: [raw_json_str, ...]} (e.g., 1 greedy + 3 T=0.7 samples)\n    Returns (pairs, stats_dict).\n    """\n    pairs = []\n    stats = Counter()\n    for row in rows:\n        qid = row["q_id"]\n        samples = samples_by_qid.get(qid) or []\n        if not samples:\n            stats["skip_no_samples"] += 1\n            continue\n        gold_json = json.dumps({"answer": row["target"]["answer"], "chunk_id": row["target"]["chunk_id"]},\n                               ensure_ascii=False, separators=(",", ":"))\n        wrongs = []\n        seen_raw = set()\n        for raw in samples:\n            r = (raw or "").strip()\n            if not r or r in seen_raw:\n                continue\n            seen_raw.add(r)\n            ok, prio, cat = classify_sample(r, row)\n            if not ok and r != gold_json:\n                wrongs.append((prio, cat, r))\n        if not wrongs:\n            stats["skip_all_correct"] += 1\n            continue\n        wrongs.sort(key=lambda x: x[0])\n        _, best_cat, rejected_json = wrongs[0]\n        pairs.append({\n            "q_id": qid,\n            "source": row.get("source", "unknown"),\n            "question": row["question"],\n            "contexts": row["contexts"],\n            "chosen": gold_json,\n            "rejected": rejected_json,\n            "reject_category": best_cat,\n        })\n        stats["kept_" + best_cat] += 1\n        if max_pairs is not None and len(pairs) >= max_pairs:\n            break\n    stats["total_pairs"] = len(pairs)\n    return pairs, dict(stats)\n\n\ndef sequence_completion_logprob(model, input_ids, attention_mask, prompt_len):\n    """Sum of log-probabilities over assistant completion tokens using logits_to_keep (memory-efficient)."""\n    import torch\n    import torch.nn.functional as F\n    start = max(0, int(prompt_len) - 1)\n    seq_len = input_ids.shape[1]\n    keep = seq_len - start\n    if keep <= 1:\n        raise ValueError("Completion has zero supervised tokens")\n    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, logits_to_keep=keep)\n    logits = outputs.logits[:, :-1, :].float()\n    targets = input_ids[:, start + 1:]\n    mask = attention_mask[:, start + 1:].float()\n    log_probs = F.log_softmax(logits, dim=-1)\n    token_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1) * mask\n    n_tok = mask.sum(dim=-1).clamp(min=1.0)\n    return token_lp.sum(dim=-1), token_lp.sum(dim=-1) / n_tok\n\n\ndef dpo_nll_loss(pi_w_sum, pi_l_sum, pi_w_mean, ref_w_sum, ref_l_sum, beta=0.1, lambda_nll=0.2):\n    """Standard DPO loss + RPO/NLL stabilizer on chosen completion to prevent format drift."""\n    import torch.nn.functional as F\n    margin = beta * ((pi_w_sum - ref_w_sum) - (pi_l_sum - ref_l_sum))\n    dpo = -F.logsigmoid(margin).mean()\n    nll = (-pi_w_mean).mean()\n    return dpo + float(lambda_nll) * nll, float(margin.mean().detach()), float((margin > 0).float().mean().detach())\n\n\ndef save_dpo_pairs(outdir, pairs, cfg, extra=None):\n    outdir = Path(outdir)\n    outdir.mkdir(parents=True, exist_ok=False)\n    path = outdir / "pairs.jsonl"\n    with path.open("w", encoding="utf-8") as f:\n        for p in pairs:\n            f.write(json.dumps(p, ensure_ascii=False) + "\\n")\n    manifest = {\n        "schema_version": "dpo_pairs_v1",\n        "policy": DPO_PAIRS_POLICY,\n        "config": cfg,\n        "n": len(pairs),\n        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),\n        "by_category": dict(Counter(p["reject_category"] for p in pairs)),\n        "by_source": dict(Counter(p["source"] for p in pairs)),\n        **(extra or {}),\n    }\n    (outdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")\n    return manifest\n\n\ndef load_dpo_pairs(dataset_dir):\n    root = Path(dataset_dir)\n    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))\n    if manifest.get("policy") != DPO_PAIRS_POLICY:\n        raise ValueError("Unexpected DPO pairs policy: %r" % (manifest.get("policy"),))\n    raw = (root / "pairs.jsonl").read_bytes()\n    if hashlib.sha256(raw).hexdigest() != manifest["sha256"]:\n        raise ValueError("SHA256 mismatch for DPO pairs")\n    pairs = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line]\n    assert len(pairs) == manifest["n"]\n    return pairs, manifest\n', "tools/sft_full_and_dpo.py", "exec"), _SD)
sd = types.SimpleNamespace(**_SD)

DRIVE_ROOT = "/content/drive/MyDrive"
WORK_DIR = Path(DRIVE_ROOT) / "LLM講座最終コンペ_sft"
PAIRS_DIR = WORK_DIR / "dpo_pairs_v1"
pairs, pairs_manifest = sd.load_dpo_pairs(PAIRS_DIR)
BASE_MODEL_DIR = pairs_manifest["config"]["source_model"]

RUN_TAG = "reader_dpo_" + datetime.now(ZoneInfo("Asia/Tokyo")).strftime("%y%m%d%H%M")
RUN_DIR = WORK_DIR / RUN_TAG
for _s in range(1, 100):
    if not RUN_DIR.exists():
        break
    RUN_DIR = WORK_DIR / ("%s_%02d" % (RUN_TAG, _s))
RUN_DIR.mkdir(parents=True, exist_ok=False)

CFG = {
    "policy": sd.DPO_MODEL_POLICY, "base_model": BASE_MODEL_DIR, "pairs_dir": str(PAIRS_DIR),
    "beta": 0.1, "lambda_nll": 0.2, "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
    "epochs": 1, "learning_rate": 5e-6, "weight_decay": 0.01, "warmup_ratio": 0.05,
    "grad_accum": 16, "max_length": 8192, "max_grad_norm": 1.0, "seed": 42,
}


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


tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_DIR)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

# Tokenize chosen & rejected completions
encoded = []
for p in pairs:
    ptxt = tokenizer.apply_chat_template([{"role": "user", "content": answer_prompt(p["question"], p["contexts"])}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
    p_ids = tokenizer(ptxt, add_special_tokens=False)["input_ids"]
    eos = tokenizer.eos_token or ""
    w_ids = tokenizer(ptxt + p["chosen"] + eos, add_special_tokens=False)["input_ids"]
    l_ids = tokenizer(ptxt + p["rejected"] + eos, add_special_tokens=False)["input_ids"]
    if (len(w_ids) > CFG["max_length"] or len(l_ids) > CFG["max_length"]
            or len(w_ids) <= len(p_ids) or len(l_ids) <= len(p_ids)):
        continue
    encoded.append({"prompt_len": len(p_ids), "w_ids": w_ids, "l_ids": l_ids})
print("[pC4] encoded DPO pairs:", len(encoded))

device = "cuda"
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
model, _load_info = Qwen3_5ForConditionalGeneration.from_pretrained(
    BASE_MODEL_DIR, dtype=dtype, attn_implementation="sdpa", output_loading_info=True
)
if any(k.startswith("model.visual.") for k in (_load_info.get("missing_keys") or [])):
    print("[pC4] restoring frozen model.visual.* weights from base Qwen/Qwen3.5-0.8B...")
    _vbase = Qwen3_5ForConditionalGeneration.from_pretrained(
        "Qwen/Qwen3.5-0.8B", revision="2fc06364715b967f1860aea9cf38778875588b17",
        dtype=dtype, low_cpu_mem_usage=True,
    )
    _msd = model.state_dict()
    for _k, _v in _vbase.state_dict().items():
        if _k.startswith("model.visual.") and _k in _msd:
            _msd[_k] = _v.to(dtype=_msd[_k].dtype)
    model.load_state_dict(_msd, strict=True)
    del _vbase, _msd
    gc.collect()
model = model.to(device)
model.config.use_cache = False
if hasattr(model.config, "text_config"):
    model.config.text_config.use_cache = False

# Step 1: Precompute reference log-probs once (zero ref_model VRAM during training!)
t0 = time.time()
model.eval()
with torch.inference_mode():
    for idx, ex in enumerate(encoded):
        for key, out_key in (("w_ids", "ref_w"), ("l_ids", "ref_l")):
            ids = torch.tensor([ex[key]], dtype=torch.long, device=device)
            mask = torch.ones_like(ids)
            lp_sum, _ = sd.sequence_completion_logprob(model, ids, mask, ex["prompt_len"])
            ex[out_key] = float(lp_sum.item())
print("[pC4] precomputed ref logps for %d pairs (%.0f s)" % (len(encoded), time.time() - t0))

# Step 2: Attach LoRA and train DPO + NLL
targets = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)
           and ".language_model." in n and not n.endswith("lm_head")]
if not targets:
    raise RuntimeError("language_model の LoRA 対象 Linear 層が見つからない")
model = get_peft_model(model, LoraConfig(r=CFG["lora_r"], lora_alpha=CFG["lora_alpha"],
                                         lora_dropout=CFG["lora_dropout"], target_modules=targets,
                                         bias="none", task_type="CAUSAL_LM"))
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()

trainable_params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(trainable_params, lr=CFG["learning_rate"], weight_decay=CFG["weight_decay"])
total_steps = max(1, math.ceil(len(encoded) / CFG["grad_accum"]) * CFG["epochs"])
scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, int(total_steps * CFG["warmup_ratio"])), total_steps)

model.train()
loss_sum = acc_sum = margin_sum = 0.0
step = 0
for ep in range(CFG["epochs"]):
    order = list(range(len(encoded)))
    random.Random(CFG["seed"] + ep).shuffle(order)
    optimizer.zero_grad(set_to_none=True)
    for idx, i in enumerate(order, 1):
        ex = encoded[i]
        w_t = torch.tensor([ex["w_ids"]], dtype=torch.long, device=device)
        l_t = torch.tensor([ex["l_ids"]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=dtype):
            pi_w_sum, pi_w_mean = sd.sequence_completion_logprob(model, w_t, torch.ones_like(w_t), ex["prompt_len"])
            pi_l_sum, _ = sd.sequence_completion_logprob(model, l_t, torch.ones_like(l_t), ex["prompt_len"])
            ref_w = torch.tensor([ex["ref_w"]], dtype=torch.float32, device=device)
            ref_l = torch.tensor([ex["ref_l"]], dtype=torch.float32, device=device)
            loss, margin, acc = sd.dpo_nll_loss(pi_w_sum, pi_l_sum, pi_w_mean, ref_w, ref_l,
                                                beta=CFG["beta"], lambda_nll=CFG["lambda_nll"])
        (loss / CFG["grad_accum"]).backward()
        loss_sum += float(loss.detach())
        margin_sum += margin
        acc_sum += acc
        if idx % CFG["grad_accum"] == 0 or idx == len(order):
            torch.nn.utils.clip_grad_norm_(trainable_params, CFG["max_grad_norm"])
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or idx == len(order):
                print("[pC4] step %d/%d loss=%.4f margin=%.3f pref_acc=%.3f"
                      % (step, total_steps, loss_sum / idx, margin_sum / idx, acc_sum / idx))

merged_dir = RUN_DIR / "merged_model"
model.eval()
merged = model.merge_and_unload()
merged.save_pretrained(merged_dir, safe_serialization=True)
tokenizer.save_pretrained(merged_dir)
summary = {
    "run_id": RUN_DIR.name, "policy": sd.DPO_MODEL_POLICY, "config": CFG,
    "n_pairs": len(encoded), "mean_loss": round(loss_sum / max(1, len(encoded)), 4),
    "mean_pref_acc": round(acc_sum / max(1, len(encoded)), 4), "seconds": round(time.time() - t0),
}
(merged_dir / "sft_provenance.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
(RUN_DIR / "dpo_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("PC4_DPO_REPORT_BEGIN")
print(json.dumps(summary, ensure_ascii=False, indent=1))
print("PC4_DPO_REPORT_END")
