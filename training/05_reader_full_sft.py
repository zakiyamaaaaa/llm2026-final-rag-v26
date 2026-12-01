# runner-job: pC2_reader_fullsft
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
# # Pillar C2: 読み手 Qwen3.5-0.8B の Full Parameter SFT（2 epochs, cosine, eff_batch=16）（runner ジョブ）
#
# `LLM講座最終コンペ_sft/pC1_reader_data_v1/`（約 3,312 行、比較型 comp2 + 拡張 hop2 + 解放 JEMHopQA + JaQuAD/NIILC/JSQuAD/awqa）
# を用いて、`Qwen/Qwen3.5-0.8B` の言語層全パラメータを Full SFT（`lr=2e-5, cosine, 2 epochs, micro_batch=1 x grad_accum=16`）する。
# 1 epoch 時点のチェックポイントと最終モデルを `LLM講座最終コンペ_sft/reader_fullsft_<RUN_ID>/` に保存する。

# %% [cell] pC2-01
# [pC2 reader_fullsft]
import gc, hashlib, importlib.metadata as _md, json, os, subprocess, sys, time, types
from collections import Counter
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
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration, Trainer, TrainingArguments

try:
    from google.colab import drive, userdata
    drive.mount("/content/drive", force_remount=False)
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
except ImportError:
    pass

_SD = {"__name__": "sft_full_and_dpo"}
exec(compile('"""Full SFT / High-Rank LoRA helpers, On-policy DPO pair selection, and cached-ref DPO+NLL loss (Pillar C).\n\nDesign highlights:\n  * Supports both Full Parameter SFT (language_model layers only, visual frozen) and High-Rank LoRA.\n  * On-policy DPO pair builder prioritizes the highest-value errors of the 0.8B reader:\n      1. Right answer string, wrong chunk_id (directly targets partial-credit chunk accuracy)\n      2. Boundary mismatch (char_f1 >= 0.4, EM = False)\n      3. Right evidence chunk chosen, wrong span extracted\n      4. Wrong chunk / invalid JSON\n  * Reference log-probs are precomputed ONCE before DPO training and cached as scalar floats per pair,\n    halving GPU memory and removing all dependency on external `trl` versions (rule 6.4, Q&A #58).\n\nPure Python + lazy PyTorch imports.\n"""\nimport hashlib\nimport json\nimport unicodedata\nfrom collections import Counter\nfrom pathlib import Path\n\nDPO_PAIRS_POLICY = "pillarC_dpo_pairs_v1"\nFULLSFT_POLICY = "pillarC_reader_fullsft_v1"\nDPO_MODEL_POLICY = "pillarC_reader_dpo_v1"\n\n\ndef norm(text):\n    return "".join(unicodedata.normalize("NFKC", text or "").casefold().split())\n\n\ndef char_f1(pred, gold):\n    p, g = norm(pred), norm(gold)\n    if not p or not g:\n        return float(p == g)\n    ov = sum((Counter(p) & Counter(g)).values())\n    return 2.0 * ov / (len(p) + len(g))\n\n\ndef parse_reader_json(raw, allowed_ids):\n    """Returns (valid_schema, answer_str, chunk_id_or_none)."""\n    try:\n        obj = json.loads(raw)\n    except (ValueError, TypeError):\n        return False, "", None\n    if not isinstance(obj, dict) or set(obj) != {"answer", "chunk_id"}:\n        return False, "", None\n    ans = obj.get("answer")\n    cid = obj.get("chunk_id")\n    if not isinstance(ans, str):\n        return False, "", None\n    if cid is not None and (type(cid) is not int or cid not in allowed_ids):\n        return False, ans, None\n    return True, ans, cid\n\n\ndef classify_sample(raw, row):\n    """Classifies one model output against row\'s ground truth. Returns (is_correct, priority, category)."""\n    allowed = {c["chunk_id"] for c in row["contexts"]}\n    valid, ans, cid = parse_reader_json(raw, allowed)\n    gold_ans = row["target"]["answer"]\n    gold_cid = row["target"]["chunk_id"]\n    gold_chunk_ids = set(row.get("valid_target_chunks") or [gold_cid])\n\n    em = bool(norm(ans)) and norm(ans) == norm(gold_ans)\n    cid_ok = cid in gold_chunk_ids\n    if valid and em and cid_ok:\n        return True, 99, "correct"\n    if not valid:\n        return False, 4, "invalid_json"\n    if em and not cid_ok:\n        return False, 1, "right_answer_wrong_chunk"\n    f1 = char_f1(ans, gold_ans)\n    if f1 >= 0.4:\n        return False, 2, "boundary_mismatch"\n    if cid_ok:\n        return False, 3, "right_chunk_wrong_span"\n    return False, 4, "wrong_chunk_and_answer"\n\n\ndef select_dpo_pairs(rows, samples_by_qid, max_pairs=None):\n    """Builds On-policy DPO (chosen, rejected) pairs from sampled SFT model outputs.\n\n    rows:           list of teacher-format rows {q_id, source, question, contexts, target, ...}\n    samples_by_qid: {q_id: [raw_json_str, ...]} (e.g., 1 greedy + 3 T=0.7 samples)\n    Returns (pairs, stats_dict).\n    """\n    pairs = []\n    stats = Counter()\n    for row in rows:\n        qid = row["q_id"]\n        samples = samples_by_qid.get(qid) or []\n        if not samples:\n            stats["skip_no_samples"] += 1\n            continue\n        gold_json = json.dumps({"answer": row["target"]["answer"], "chunk_id": row["target"]["chunk_id"]},\n                               ensure_ascii=False, separators=(",", ":"))\n        wrongs = []\n        seen_raw = set()\n        for raw in samples:\n            r = (raw or "").strip()\n            if not r or r in seen_raw:\n                continue\n            seen_raw.add(r)\n            ok, prio, cat = classify_sample(r, row)\n            if not ok and r != gold_json:\n                wrongs.append((prio, cat, r))\n        if not wrongs:\n            stats["skip_all_correct"] += 1\n            continue\n        wrongs.sort(key=lambda x: x[0])\n        _, best_cat, rejected_json = wrongs[0]\n        pairs.append({\n            "q_id": qid,\n            "source": row.get("source", "unknown"),\n            "question": row["question"],\n            "contexts": row["contexts"],\n            "chosen": gold_json,\n            "rejected": rejected_json,\n            "reject_category": best_cat,\n        })\n        stats["kept_" + best_cat] += 1\n        if max_pairs is not None and len(pairs) >= max_pairs:\n            break\n    stats["total_pairs"] = len(pairs)\n    return pairs, dict(stats)\n\n\ndef sequence_completion_logprob(model, input_ids, attention_mask, prompt_len):\n    """Sum of log-probabilities over assistant completion tokens using logits_to_keep (memory-efficient)."""\n    import torch\n    import torch.nn.functional as F\n    start = max(0, int(prompt_len) - 1)\n    seq_len = input_ids.shape[1]\n    keep = seq_len - start\n    if keep <= 1:\n        raise ValueError("Completion has zero supervised tokens")\n    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, logits_to_keep=keep)\n    logits = outputs.logits[:, :-1, :].float()\n    targets = input_ids[:, start + 1:]\n    mask = attention_mask[:, start + 1:].float()\n    log_probs = F.log_softmax(logits, dim=-1)\n    token_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1) * mask\n    n_tok = mask.sum(dim=-1).clamp(min=1.0)\n    return token_lp.sum(dim=-1), token_lp.sum(dim=-1) / n_tok\n\n\ndef dpo_nll_loss(pi_w_sum, pi_l_sum, pi_w_mean, ref_w_sum, ref_l_sum, beta=0.1, lambda_nll=0.2):\n    """Standard DPO loss + RPO/NLL stabilizer on chosen completion to prevent format drift."""\n    import torch.nn.functional as F\n    margin = beta * ((pi_w_sum - ref_w_sum) - (pi_l_sum - ref_l_sum))\n    dpo = -F.logsigmoid(margin).mean()\n    nll = (-pi_w_mean).mean()\n    return dpo + float(lambda_nll) * nll, float(margin.mean().detach()), float((margin > 0).float().mean().detach())\n\n\ndef save_dpo_pairs(outdir, pairs, cfg, extra=None):\n    outdir = Path(outdir)\n    outdir.mkdir(parents=True, exist_ok=False)\n    path = outdir / "pairs.jsonl"\n    with path.open("w", encoding="utf-8") as f:\n        for p in pairs:\n            f.write(json.dumps(p, ensure_ascii=False) + "\\n")\n    manifest = {\n        "schema_version": "dpo_pairs_v1",\n        "policy": DPO_PAIRS_POLICY,\n        "config": cfg,\n        "n": len(pairs),\n        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),\n        "by_category": dict(Counter(p["reject_category"] for p in pairs)),\n        "by_source": dict(Counter(p["source"] for p in pairs)),\n        **(extra or {}),\n    }\n    (outdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")\n    return manifest\n\n\ndef load_dpo_pairs(dataset_dir):\n    root = Path(dataset_dir)\n    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))\n    if manifest.get("policy") != DPO_PAIRS_POLICY:\n        raise ValueError("Unexpected DPO pairs policy: %r" % (manifest.get("policy"),))\n    raw = (root / "pairs.jsonl").read_bytes()\n    if hashlib.sha256(raw).hexdigest() != manifest["sha256"]:\n        raise ValueError("SHA256 mismatch for DPO pairs")\n    pairs = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line]\n    assert len(pairs) == manifest["n"]\n    return pairs, manifest\n', "tools/sft_full_and_dpo.py", "exec"), _SD)
sd = types.SimpleNamespace(**_SD)

DRIVE_ROOT = "/content/drive/MyDrive"
WORK_DIR = Path(DRIVE_ROOT) / "LLM講座最終コンペ_sft"
DATASET_DIR = WORK_DIR / "pC1_reader_data_v1"
MODEL_ID = "Qwen/Qwen3.5-0.8B"
MODEL_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"

RUN_TAG = "reader_fullsft_" + datetime.now(ZoneInfo("Asia/Tokyo")).strftime("%y%m%d%H%M")
RUN_DIR = WORK_DIR / RUN_TAG
for _s in range(1, 100):
    if not RUN_DIR.exists():
        break
    RUN_DIR = WORK_DIR / ("%s_%02d" % (RUN_TAG, _s))
RUN_DIR.mkdir(parents=True, exist_ok=False)

TRAIN_MODE = "full"   # "full" (言語層全パラメータ, A100推奨) | "lora" (r=64, alpha=128)
CFG = {
    "policy": sd.FULLSFT_POLICY, "train_mode": TRAIN_MODE, "model": MODEL_ID, "revision": MODEL_REVISION,
    "epochs": 2.0, "learning_rate": 2e-5 if TRAIN_MODE == "full" else 1e-4,
    "weight_decay": 0.01, "warmup_ratio": 0.05,
    "micro_batch_size": 1, "gradient_accumulation_steps": 16, "max_length": 8192,
    "max_new_tokens": 256, "dev_eval_size": 120, "seed": 42,
}


def answer_prompt(question, contexts):
    # Official baseline/v14 prompt verbatim
    context_text = "\n\n".join("[chunk_id=%d] %s\n%s" % (c["chunk_id"], c["title"], c["text"]) for c in contexts)
    return (
        "次の資料だけを根拠に質問に答えてください。資料から答えを確定できない場合は"
        "answer を「資料からは特定できません」、chunk_id を null としてください。\n"
        "回答の説明は含めず、JSONだけを返してください。キーは answer と chunk_id の2つです。"
        "answer は短い回答文字列、chunk_id は回答の根拠として最も直接的な資料の chunk_id(整数)を1つだけにしてください。\n"
        '形式: {"answer":"回答文字列","chunk_id":整数}\n\n'
        "資料:\n" + context_text + "\n\n質問: " + question
    )


manifest = json.loads((DATASET_DIR / "manifest.json").read_text(encoding="utf-8"))
rows = {}
for sp in ("train", "dev"):
    raw = (DATASET_DIR / (sp + ".jsonl")).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == manifest["files"][sp]["sha256"]
    rows[sp] = [json.loads(l) for l in raw.decode("utf-8").splitlines() if l]
print("[pC2] loaded train=%d dev=%d" % (len(rows["train"]), len(rows["dev"])))

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token


def encode_split(split_rows):
    enc, kept, skip = [], [], 0
    for r in split_rows:
        ptxt = tokenizer.apply_chat_template([{"role": "user", "content": answer_prompt(r["question"], r["contexts"])}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=False)
        tgt_json = json.dumps({"answer": r["target"]["answer"], "chunk_id": r["target"]["chunk_id"]},
                              ensure_ascii=False, separators=(",", ":"))
        ftxt = ptxt + tgt_json + (tokenizer.eos_token or "")
        p_ids = tokenizer(ptxt, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(ftxt, add_special_tokens=False)["input_ids"]
        if len(f_ids) > CFG["max_length"] or len(f_ids) <= len(p_ids) or f_ids[:len(p_ids)] != p_ids:
            skip += 1
            continue
        labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
        enc.append({"input_ids": f_ids, "attention_mask": [1] * len(f_ids), "labels": labels})
        kept.append(r)
    return enc, kept, skip


train_enc, train_kept, train_skip = encode_split(rows["train"])
dev_enc, dev_kept, dev_skip = encode_split(rows["dev"])
print("[pC2] encoded train=%d (skip %d) dev=%d (skip %d)" % (len(train_enc), train_skip, len(dev_enc), dev_skip))


def collate(batch):
    n = max(len(r["input_ids"]) for r in batch)
    return {
        "input_ids": torch.tensor([r["input_ids"] + [tokenizer.pad_token_id] * (n - len(r["input_ids"])) for r in batch], dtype=torch.long),
        "attention_mask": torch.tensor([r["attention_mask"] + [0] * (n - len(r["attention_mask"])) for r in batch], dtype=torch.long),
        "labels": torch.tensor([r["labels"] + [-100] * (n - len(r["labels"])) for r in batch], dtype=torch.long),
    }


class CompletionTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        pos = (labels != -100).nonzero(as_tuple=False)
        start = max(0, int(pos[:, 1].min()) - 1)
        out = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                    use_cache=False, logits_to_keep=labels.shape[1] - start)
        logits = out.logits[:, :-1, :].contiguous().float()
        targets = labels[:, start + 1:].contiguous()
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)
        return (loss, out) if return_outputs else loss


@torch.inference_mode()
def eval_reader(model, eval_rows):
    model.eval()
    c = Counter()
    by_src = {}
    f1_sum = 0.0
    for r in eval_rows:
        ptxt = tokenizer.apply_chat_template([{"role": "user", "content": answer_prompt(r["question"], r["contexts"])}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = tokenizer(ptxt, return_tensors="pt", add_special_tokens=False).to(model.device)
        gen = model.generate(**inp, do_sample=False, max_new_tokens=CFG["max_new_tokens"],
                             pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        raw = tokenizer.decode(gen[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        ok, _, cat = sd.classify_sample(raw, r)
        allowed = {x["chunk_id"] for x in r["contexts"]}
        valid, ans, cid = sd.parse_reader_json(raw, allowed)
        em = bool(sd.norm(ans)) and sd.norm(ans) == sd.norm(r["target"]["answer"])
        c.update(n=1, em=int(em), joint=int(ok), schema_valid=int(valid))
        c["cat_" + cat] += 1
        src = r.get("source", "unknown")
        by_src.setdefault(src, Counter()).update(n=1, em=int(em), joint=int(ok))
        f1_sum += sd.char_f1(ans, r["target"]["answer"])
    n = max(1, c["n"])
    src_out = {s: {"n": sc["n"], "em": round(sc["em"] / max(1, sc["n"]), 4),
                   "joint": round(sc["joint"] / max(1, sc["n"]), 4)} for s, sc in sorted(by_src.items())}
    return {"n": c["n"], "em": round(c["em"] / n, 4), "joint": round(c["joint"] / n, 4),
            "char_f1": round(f1_sum / n, 4), "schema_valid": round(c["schema_valid"] / n, 4), "by_source": src_out}


dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
model = Qwen3_5ForConditionalGeneration.from_pretrained(MODEL_ID, revision=MODEL_REVISION, dtype=dtype,
                                                        attn_implementation="sdpa").to("cuda")
model.config.use_cache = False
if hasattr(model.config, "text_config"):
    model.config.text_config.use_cache = False
if TRAIN_MODE == "full":
    for name, p in model.named_parameters():
        p.requires_grad = ("visual" not in name)
else:
    from peft import LoraConfig, get_peft_model
    targets = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)
               and ".language_model." in n and not n.endswith("lm_head")]
    model = get_peft_model(model, LoraConfig(r=64, lora_alpha=128, lora_dropout=0.05,
                                             target_modules=targets, bias="none", task_type="CAUSAL_LM"))
    model.enable_input_require_grads()
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

# Round-robin dev slice covering hop2, comp2, jemhop, single
_by_src = {}
for _r in dev_kept:
    _by_src.setdefault(_r.get("source", "unknown"), []).append(_r)
_interleaved = []
_src_order = ["hop2", "comp2", "jemhop", "single"] + [k for k in sorted(_by_src) if k not in ("hop2", "comp2", "jemhop", "single")]
while any(_by_src.values()):
    for _s in _src_order:
        if _by_src.get(_s):
            _interleaved.append(_by_src[_s].pop(0))
eval_slice = _interleaved[:CFG["dev_eval_size"]]
before = eval_reader(model, eval_slice)
print("[pC2] dev BEFORE:", json.dumps(before, ensure_ascii=False))

args = TrainingArguments(
    output_dir=str(RUN_DIR / "checkpoints"),
    num_train_epochs=CFG["epochs"], learning_rate=CFG["learning_rate"],
    per_device_train_batch_size=CFG["micro_batch_size"], gradient_accumulation_steps=CFG["gradient_accumulation_steps"],
    weight_decay=CFG["weight_decay"], warmup_ratio=CFG["warmup_ratio"], lr_scheduler_type="cosine",
    max_grad_norm=1.0, bf16=(dtype == torch.bfloat16), fp16=(dtype == torch.float16),
    gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
    save_strategy="epoch", save_total_limit=2, logging_steps=25,
    report_to="none", optim="adamw_torch",
    seed=CFG["seed"], data_seed=CFG["seed"],
    remove_unused_columns=False, label_names=["labels"], dataloader_num_workers=0,
)
trainer = CompletionTrainer(model=model, args=args, train_dataset=train_enc, data_collator=collate, processing_class=tokenizer)
trainer.model_accepts_loss_kwargs = False
t0 = time.time()
tr = trainer.train()
elapsed = round(time.time() - t0)
after = eval_reader(trainer.model, eval_slice)
print("[pC2] dev AFTER:", json.dumps(after, ensure_ascii=False))

merged_dir = RUN_DIR / "merged_model"
out_model = trainer.model.merge_and_unload() if TRAIN_MODE != "full" else trainer.model
out_model.save_pretrained(merged_dir, safe_serialization=True)
tokenizer.save_pretrained(merged_dir)
summary = {
    "run_id": RUN_DIR.name, "policy": sd.FULLSFT_POLICY, "config": CFG,
    "train_metrics": tr.metrics, "before": before, "after": after, "seconds": elapsed,
}
(merged_dir / "sft_provenance.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
(RUN_DIR / "sft_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("PC2_FULLSFT_REPORT_BEGIN")
print(json.dumps(summary, ensure_ascii=False, indent=1))
print("PC2_FULLSFT_REPORT_END")
