# runner-job: pB2_planner_sft
# runner-gpu: A100
# source: tools/build_pillar_b.py（tools の builder が生成。編集しない）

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
# # Pillar B2: 検索専用 Query-Planner 0.8B の SFT 学習（runner ジョブ）
#
# `LLM講座最終コンペ_sft/planner_data_v1/` を読み込み、`Qwen/Qwen3.5-0.8B` に対して LoRA (r=32/α=64, cosine, 2 epochs)
# で Query-Planner（`{"need_hop2", "bridge_entity", "hop2_query"}` の生成）を学習し、
# マージ済みモデルを `LLM講座最終コンペ_sft/planner_<RUN_ID>/merged_model` に保存する。
# 学習前後の dev 診断（need_hop2 正答率・bridge_entity EM・hop2_query F1）を出力する。

# %% [cell] pB2-01
# [pB2 planner_sft]
import gc, hashlib, importlib.metadata as _md, json, os, shutil, subprocess, sys, time, types
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

# Ensure peft / accelerate / transformers are installed cleanly without changing torch, and remove incompatible torchao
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
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration, Trainer, TrainingArguments

try:
    from google.colab import drive, userdata
    drive.mount("/content/drive", force_remount=False)
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
except ImportError:
    pass

_QP = {"__name__": "query_planner"}
exec(compile('"""Search-stage Query-Planner 0.8B helpers (Pillar B).\n\nRule compliance (public Q&A #39, #43, #60, #61):\n  * Runs strictly in the retrieval stage (before Step 6.2), and releases VRAM completely before\n    Step 7.2 launches the answering LLM (never two LLMs loaded simultaneously).\n  * Fixed instruction + retrieved chunks + question only (zero few-shot examples: Q&A #43).\n  * Planner output is used ONLY to pick search queries / article candidates; it is NEVER placed\n    into `generation_inputs` chunk text.\n\nPure Python, prints nothing.\n"""\nimport json\nimport re\nimport unicodedata\n\ntry:\n    from tools.context_selection import article_key, norm_text, title_surface\n    from tools.title_idf import rerank_text\nexcept ImportError:\n    pass\n\nPLANNER_POLICY = "pillarB_query_planner_v1"\nPLANNER_SCHEMA = {\n    "type": "object",\n    "properties": {\n        "need_hop2": {"type": "boolean"},\n        "bridge_entity": {"type": "string"},\n        "hop2_query": {"type": "string"},\n    },\n    "required": ["need_hop2", "bridge_entity", "hop2_query"],\n    "additionalProperties": False,\n}\n_PAREN = re.compile(r"\\s*[（(][^（()）]*[)）]\\s*$")\n_QUOTES = "「」『』\\"\'“”‘’()（）[]【】"\n\n\ndef _raw_title(title):\n    return _PAREN.sub("", unicodedata.normalize("NFKC", title or "")).strip()\n\n\ndef planner_prompt(question, first_chunks, max_chars=450, max_chunks=4):\n    """Fixed instruction + top first-stage chunks + question (no examples: Q&A #43)."""\n    blocks = []\n    for idx, c in enumerate(first_chunks[:max_chunks], 1):\n        heading = (c.get("section_heading") or "").strip()\n        head = ("%s - %s" % (c["title"], heading)) if heading else c["title"]\n        blocks.append("[%d] %s\\n%s" % (idx, head, (c.get("text") or "")[:max_chars]))\n    docs = "\\n\\n".join(blocks)\n    return (\n        "次の質問と1段目の検索資料を読んでください。\\n"\n        "この質問に答えるために別の Wikipedia 記事を追加で検索する必要があるかを判定し、JSONだけを返してください。\\n"\n        "キーは need_hop2 (true または false)、bridge_entity (次に調べるべき記事名、不要なら空文字)、"\n        "hop2_query (追加検索用の短い単一質問文、不要なら空文字) の3つです。\\n"\n        \'形式: {"need_hop2":true,"bridge_entity":"記事名","hop2_query":"検索文"}\\n\\n\'\n        "資料:\\n" + docs + "\\n\\n質問: " + question\n    )\n\n\ndef parse_planner_output(raw, max_entity_chars=40, max_query_chars=120):\n    """Parses Query-Planner JSON output safely. Returns normalized dict."""\n    default = {"need_hop2": False, "bridge_entity": "", "hop2_query": ""}\n    if not isinstance(raw, str) or not raw.strip():\n        return default\n    try:\n        payload = json.loads(raw.strip())\n    except ValueError:\n        return default\n    if not isinstance(payload, dict):\n        return default\n    need = bool(payload.get("need_hop2", False))\n    ent = payload.get("bridge_entity") if isinstance(payload.get("bridge_entity"), str) else ""\n    qry = payload.get("hop2_query") if isinstance(payload.get("hop2_query"), str) else ""\n    ent = unicodedata.normalize("NFKC", ent).strip().strip(_QUOTES).strip()[:max_entity_chars]\n    qry = unicodedata.normalize("NFKC", qry).strip().strip(_QUOTES).strip()[:max_query_chars]\n    if not need or (not ent and not qry):\n        return default\n    if not qry and ent:\n        qry = ent\n    return {"need_hop2": True, "bridge_entity": ent, "hop2_query": qry}\n\n\ndef build_planner_target(row, first_chunks, article_titles=None):\n    """Mechanically builds Query-Planner supervision target from a pool_v2 row."""\n    src = row.get("source")\n    first_keys = {article_key(c["title"]) for c in first_chunks[:4]}\n    titles = article_titles or {}\n\n    if src == "hop2":\n        bridge = _raw_title(row.get("bridge") or "")\n        q2 = (row.get("r2_question") or "").strip()\n        if bridge and q2:\n            return {"need_hop2": True, "bridge_entity": bridge, "hop2_query": q2}\n        return None\n\n    if src == "comp2":\n        keys = row.get("keys") or []\n        r_qs = [row.get("r1_question") or "", row.get("r2_question") or ""]\n        hops = row.get("hops") or []\n        missing = [(k, h.get("title") or titles.get(k, k), q)\n                   for k, h, q in zip(keys, hops, r_qs) if k not in first_keys and q]\n        if missing:\n            _, t_miss, q_miss = missing[0]\n            return {"need_hop2": True, "bridge_entity": _raw_title(t_miss), "hop2_query": q_miss.strip()}\n        return {"need_hop2": False, "bridge_entity": "", "hop2_query": ""}\n\n    if src == "jemhop":\n        derivs = row.get("derivations") or []\n        keys = row.get("keys") or []\n        if row.get("type") == "compositional" and len(derivs) >= 2:\n            d2 = derivs[-1]\n            subj = _raw_title(d2.get("subject") or "")\n            rel = (d2.get("relation") or "").strip()\n            if subj and rel:\n                return {"need_hop2": True, "bridge_entity": subj, "hop2_query": "%sの%sは何ですか？" % (subj, rel)}\n            return None\n        # comparison JEMHopQA\n        missing = [(k, d) for k, d in zip(keys, derivs) if k not in first_keys]\n        if missing:\n            _, d = missing[0]\n            subj = _raw_title(d.get("subject") or "")\n            rel = (d.get("relation") or "").strip()\n            if subj and rel:\n                return {"need_hop2": True, "bridge_entity": subj, "hop2_query": "%sの%sは何ですか？" % (subj, rel)}\n            return None\n        return {"need_hop2": False, "bridge_entity": "", "hop2_query": ""}\n\n    if src == "single":\n        return {"need_hop2": False, "bridge_entity": "", "hop2_query": ""}\n\n    return None\n\n\ndef assemble_with_planner(bridge, para, first, expanded_title, planner_entity_chunks, planner_search_chunks,\n                          keys_by_kind, plan, k=8):\n    """Adaptive context assembly combining Pillar A (v14+IDF+section_heading) and Pillar B (Query-Planner).\n\n    When plan[\'need_hop2\'] is False: falls back identically to v14/v21b (`k=8, first=4, qtitle=2, link=2`).\n    When plan[\'need_hop2\'] is True:  reserves slots for planner_entity (1) + planner_search (1) alongside\n      first (3), qtitle (2), and link (1, plus fallback for any unused planner slot), always returning k chunks\n      ordered by original-question reranker score (`score`).\n    """\n    if not plan.get("need_hop2"):\n        pol = {"k": k, "first": min(4, k), "qtitle": 2, "link": 2}\n        return para.assemble_sel(bridge, first, expanded_title, pol, keys_by_kind)\n\n    chosen, seen = [], set()\n\n    def take(c):\n        if len(chosen) < k and c["chunk_id"] not in seen:\n            chosen.append(c)\n            seen.add(c["chunk_id"])\n            return True\n        return False\n\n    # 1. Top 3 first-stage chunks\n    for c in first[:3]:\n        take(c)\n\n    # 2. Up to 2 qtitle articles (best chunk by title + orig_question `sel`)\n    for key in (keys_by_kind.get("qtitle") or [])[:2]:\n        ranked = sorted(expanded_title.get(key, []), key=lambda c: (-c.get("sel", c["score"]), c["chunk_id"]))\n        for c in ranked:\n            if take(c):\n                break\n\n    # 3. Planner bridge_entity best chunk (by hop2_query `sel`)\n    for c in sorted(planner_entity_chunks or [], key=lambda c: (-c.get("sel", c["score"]), c["chunk_id"])):\n        if take(c):\n            break\n\n    # 4. Planner 2nd-stage full-search best chunk (BM25+Ruri ranked by hop2_query `sel`)\n    for c in sorted(planner_search_chunks or [], key=lambda c: (-c.get("sel", c["score"]), c["chunk_id"])):\n        if take(c):\n            break\n\n    # 5. IDF link articles to fill remaining slots (at least 1, up to 2 if planner slot was empty/duplicate)\n    for key in (keys_by_kind.get("link") or [])[:2]:\n        if len(chosen) >= k:\n            break\n        ranked = sorted(expanded_title.get(key, []), key=lambda c: (-c.get("sel", c["score"]), c["chunk_id"]))\n        for c in ranked:\n            if take(c):\n                break\n\n    # 6. Pad from remaining first-stage chunks if still < k\n    for c in first[3:]:\n        if len(chosen) >= k:\n            break\n        take(c)\n\n    return sorted(chosen, key=lambda c: (-c["score"], c["chunk_id"]))\n', "tools/query_planner.py", "exec"), _QP)
qp = types.SimpleNamespace(**_QP)

DRIVE_ROOT = "/content/drive/MyDrive"
WORK_DIR = Path(DRIVE_ROOT) / "LLM講座最終コンペ_sft"
DATASET_DIR = WORK_DIR / "planner_data_v1"
MODEL_ID = "Qwen/Qwen3.5-0.8B"
MODEL_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"

RUN_TAG = "planner_" + datetime.now(ZoneInfo("Asia/Tokyo")).strftime("%y%m%d%H%M")
RUN_DIR = WORK_DIR / RUN_TAG
for _s in range(1, 100):
    if not RUN_DIR.exists():
        break
    RUN_DIR = WORK_DIR / ("%s_%02d" % (RUN_TAG, _s))
RUN_DIR.mkdir(parents=True, exist_ok=False)

CFG = {
    "policy": qp.PLANNER_POLICY, "model": MODEL_ID, "revision": MODEL_REVISION,
    "lora_r": 32, "lora_alpha": 64, "lora_dropout": 0.05,
    "epochs": 1.0, "learning_rate": 1e-4, "weight_decay": 0.01, "warmup_ratio": 0.05,
    "micro_batch_size": 1, "gradient_accumulation_steps": 16, "max_length": 4096,
    "max_new_tokens": 96, "dev_eval_size": 120, "seed": 42,
}

manifest = json.loads((DATASET_DIR / "manifest.json").read_text(encoding="utf-8"))
assert manifest["policy"] == qp.PLANNER_POLICY
rows = {}
for sp in ("train", "dev"):
    raw = (DATASET_DIR / (sp + ".jsonl")).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == manifest["files"][sp]["sha256"]
    rows[sp] = [json.loads(l) for l in raw.decode("utf-8").splitlines() if l]
print("[pB2] train=%d dev=%d" % (len(rows["train"]), len(rows["dev"])))

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token


def encode_split(split_rows):
    enc, kept, skip = [], [], 0
    for r in split_rows:
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": r["prompt"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        full_text = prompt_text + r["target_json"] + (tokenizer.eos_token or "")
        p_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
        if len(f_ids) > CFG["max_length"] or len(f_ids) <= len(p_ids) or f_ids[:len(p_ids)] != p_ids:
            skip += 1
            continue
        labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
        enc.append({"input_ids": f_ids, "attention_mask": [1] * len(f_ids), "labels": labels})
        kept.append(r)
    return enc, kept, skip


train_enc, train_kept, train_skip = encode_split(rows["train"])
dev_enc, dev_kept, dev_skip = encode_split(rows["dev"])
print("[pB2] encoded train=%d (skip %d) dev=%d (skip %d)" % (len(train_enc), train_skip, len(dev_enc), dev_skip))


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


def _f1(a, b):
    a, b = (a or "").strip().lower(), (b or "").strip().lower()
    if not a or not b:
        return float(a == b)
    ov = sum((Counter(a) & Counter(b)).values())
    return 2.0 * ov / (len(a) + len(b))


@torch.inference_mode()
def eval_planner(model, eval_rows):
    model.eval()
    n = len(eval_rows)
    need_ok = ent_ok = n_pos = 0
    q_f1_sum = 0.0
    for r in eval_rows:
        ptxt = tokenizer.apply_chat_template([{"role": "user", "content": r["prompt"]}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = tokenizer(ptxt, return_tensors="pt", add_special_tokens=False).to(model.device)
        gen = model.generate(**inp, do_sample=False, max_new_tokens=CFG["max_new_tokens"],
                             pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        raw = tokenizer.decode(gen[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        pred = qp.parse_planner_output(raw)
        gold = r["target"]
        need_ok += int(pred["need_hop2"] == gold["need_hop2"])
        if gold["need_hop2"]:
            n_pos += 1
            ent_ok += int(pred["bridge_entity"].lower() == gold["bridge_entity"].lower())
            q_f1_sum += _f1(pred["hop2_query"], gold["hop2_query"])
    return {
        "n": n, "need_hop2_acc": round(need_ok / max(1, n), 4),
        "n_pos": n_pos, "bridge_entity_em": round(ent_ok / max(1, n_pos), 4),
        "hop2_query_char_f1": round(q_f1_sum / max(1, n_pos), 4),
    }


dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
base = Qwen3_5ForConditionalGeneration.from_pretrained(MODEL_ID, revision=MODEL_REVISION, dtype=dtype,
                                                       attn_implementation="sdpa").to("cuda")
base.config.use_cache = False
if hasattr(base.config, "text_config"):
    base.config.text_config.use_cache = False
targets = [n for n, m in base.named_modules() if isinstance(m, torch.nn.Linear)
           and ".language_model." in n and not n.endswith("lm_head")]
model = get_peft_model(base, LoraConfig(r=CFG["lora_r"], lora_alpha=CFG["lora_alpha"],
                                        lora_dropout=CFG["lora_dropout"], target_modules=targets,
                                        bias="none", task_type="CAUSAL_LM"))
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()

# Round-robin dev slice across all sources (hop2, comp2, jemhop, single)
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
before = eval_planner(model, eval_slice)
print("[pB2] dev BEFORE:", json.dumps(before, ensure_ascii=False))

args = TrainingArguments(
    output_dir="/tmp/pb2_checkpoints",
    num_train_epochs=CFG["epochs"], learning_rate=CFG["learning_rate"],
    per_device_train_batch_size=CFG["micro_batch_size"], gradient_accumulation_steps=CFG["gradient_accumulation_steps"],
    weight_decay=CFG["weight_decay"], warmup_ratio=CFG["warmup_ratio"], lr_scheduler_type="cosine",
    max_grad_norm=1.0, bf16=(dtype == torch.bfloat16), fp16=(dtype == torch.float16),
    gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
    save_strategy="no", logging_steps=25,
    report_to="none", optim="adamw_torch", seed=CFG["seed"], data_seed=CFG["seed"],
    remove_unused_columns=False, label_names=["labels"], dataloader_num_workers=0,
)
trainer = CompletionTrainer(model=model, args=args, train_dataset=train_enc, data_collator=collate, processing_class=tokenizer)
trainer.model_accepts_loss_kwargs = False
t0 = time.time()
tr = trainer.train()
elapsed = round(time.time() - t0)
after = eval_planner(trainer.model, eval_slice)
print("[pB2] dev AFTER:", json.dumps(after, ensure_ascii=False))

# Save to local SSD first, verify safetensors integrity, then fsync-copy to Drive
local_merged = Path("/tmp/pb2_merged_model")
if local_merged.exists():
    shutil.rmtree(local_merged)
trainer.model.eval()
merged = trainer.model.merge_and_unload()
merged.save_pretrained(local_merged, safe_serialization=True)
tokenizer.save_pretrained(local_merged)
from safetensors import safe_open
with safe_open(str(local_merged / "model.safetensors"), framework="pt") as _sf:
    _n_tensors = len(list(_sf.keys()))
assert _n_tensors >= 400, "unexpected tensor count: %d" % _n_tensors

merged_dir = RUN_DIR / "merged_model"
merged_dir.mkdir(parents=True, exist_ok=False)
for _fp in local_merged.iterdir():
    if _fp.is_file():
        _dst = merged_dir / _fp.name
        with open(_fp, "rb") as _rf, open(_dst, "wb") as _wf:
            shutil.copyfileobj(_rf, _wf, length=8 * 1024 * 1024)
            _wf.flush()
            os.fsync(_wf.fileno())
assert (merged_dir / "model.safetensors").stat().st_size == (local_merged / "model.safetensors").stat().st_size
summary = {
    "run_id": RUN_DIR.name, "policy": qp.PLANNER_POLICY, "config": CFG, "n_tensors": _n_tensors,
    "train_metrics": tr.metrics, "before": before, "after": after, "seconds": elapsed,
}
(merged_dir / "planner_provenance.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
(RUN_DIR / "planner_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("PLANNER_TRAIN_REPORT_BEGIN")
print(json.dumps(summary, ensure_ascii=False, indent=1))
print("PLANNER_TRAIN_REPORT_END")
