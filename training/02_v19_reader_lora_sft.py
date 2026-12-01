# runner-job: v19_sft
# runner-gpu: A100
# source: tools/build_v19.py（tools の builder が生成。編集しない）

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
# # v19 SFT（runner のジョブ）: v14 公式と同じ作り方の資料8件で、読み手を学習し直す → LoRA SFT
#
# 教師は直前のジョブ（v19 教師作成）が作る `LLM講座最終コンペ_sft/v19teacher/v19_dataset`。Drive にある最新の v19 教師を自動で選ぶ。
# v11 からの変更は**教師だけ**（資料の作り方を v14 公式と同じにし、2段の問題を 1,000 → 約 1,500 に増やした。train は約 2,400 → 約 2,900）。LoRA r16/α32、lr 1e-4、1 epoch、元のプロンプトは v11（v9）と同じ。
# 保存先は `LLM講座最終コンペ_sft/<RUN_ID>/`（`adapter/`・`merged_model/`・`training_metrics.json`・`sft_summary.json`）。公式ノートブック `rag_sft_v19_official.ipynb` は、最新の v19 の merged_model を自動で選ぶ。
# dev の先頭 96 問で学習前後を比べる（学習時の診断で、代理評価ではない）。

# %% [markdown]
# ## Step 0: ライブラリを準備
# vLLMのwheelは学習には不要です。実行後はセッションを再起動してください。

# %% [cell] sft-setup
import importlib.metadata as md
import subprocess, sys
from pathlib import Path
constraint_lines = ["torch==" + md.version("torch")]
try:
    constraint_lines.append("torchvision==" + md.version("torchvision"))
except md.PackageNotFoundError:
    pass
constraints = Path("/tmp/sft_constraints.txt")
constraints.write_text("\n".join(constraint_lines) + "\n")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-c", str(constraints),
    "transformers==5.13.1", "peft==0.21.2", "accelerate==1.12.0",
    "sudachipy==0.6.11", "sudachidict-core==20260428"], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchcodec", "torchao"], check=True)
print("完了（runner のジョブは別プロセスなので、再起動は不要）。")

# %% [markdown]
# ## Step 1: 実験・データ・学習設定
# 教師データ件数は対応が見つかった数が上限です。対応基準を自動で緩めません。

# %% [cell] sft-config
import google.colab
import json, os, time, gc, hashlib, platform
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from collections import Counter
import importlib.metadata as md

MODEL_ID = "Qwen/Qwen3.5-0.8B"
MODEL_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
HF_REPO = "bumbuboon/llm-course-final-2026"
HF_REVISION = "e8041a0494e1583fac9eac42699df44619cf84a3"
JSQUAD_REVISION = "6f071c09316baae89c3d083a90985b4b1cb9968c"
JSQUAD_SHA256 = "3879e9df049fc4779429e33ef19c0b2685947e211fef538dc85a0561f40e36d0"
LOCAL_DATA = "/content/rag_data"
WORK_DIR = "/content/drive/MyDrive/LLM講座最終コンペ_sft"
RESUME_FROM_CHECKPOINT = ""  # checkpoint-Nの絶対パス。署名が同じデータ・設定のcheckpointだけ再開できる。
TRAIN_CFG = {"seed": 42, "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
    "epochs": 1.0, "learning_rate": 0.0001, "weight_decay": 0.0, "warmup_ratio": 0.03,
    "micro_batch_size": 1, "gradient_accumulation_steps": 8, "max_grad_norm": 1.0,
    "max_length": 8192, "min_train_examples": 32, "min_dev_examples": 8,
    "dev_generation_size": 96, "max_new_tokens": 1024}
EXPORT_MERGED_MODEL = True
EXPECTED_PACKAGES = {"transformers": "5.13.1", "peft": "0.21.2", "accelerate": "1.12.0", "sudachipy": "0.6.11"}
for package, version in EXPECTED_PACKAGES.items():
    if md.version(package) != version:
        raise RuntimeError(package + "の版が不一致。Step 0実行後に再起動してください")
from google.colab import drive, userdata
drive.mount("/content/drive", force_remount=False)
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
V19_TEACHER_POLICY = "v19_v14ctx_k8_gold_v1"


def find_latest_v19_teacher(work_dir):
    # v19 の教師作成ジョブが保存した、いちばん新しい v19 教師を選ぶ
    found = []
    for path in sorted(Path(work_dir).glob("*/v19_dataset/dataset_manifest.json")):
        try:
            manifest_cfg = json.loads(path.read_text(encoding="utf-8")).get("config") or {}
        except (OSError, ValueError):
            continue
        if manifest_cfg.get("alignment_policy") == V19_TEACHER_POLICY:
            found.append(path.parent)
    if not found:
        raise FileNotFoundError("v19 の教師データが見つからない。先に v19 の教師作成ジョブを最後まで実行すること")
    print("v19 の教師データ:", [p.parent.name for p in found], "→ 使うのは", found[-1].parent.name)
    return str(found[-1])


TEACHER_DATASET_DIR = find_latest_v19_teacher(WORK_DIR)
DATA_CFG = json.loads((Path(TEACHER_DATASET_DIR) / "dataset_manifest.json").read_text(encoding="utf-8"))["config"]
if DATA_CFG.get("alignment_policy") != V19_TEACHER_POLICY:
    raise ValueError("v19 の教師データではありません")
if not os.environ["HF_TOKEN"]:
    raise RuntimeError("ColabシークレットHF_TOKENが必要です")
def save_json(path, value):
    path = Path(path); temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temp.replace(path)
requested = datetime.now(ZoneInfo("Asia/Tokyo")).strftime("%y%m%d%H%M")
for suffix in range(10000):
    RUN_ID = requested if suffix == 0 else requested + "_%02d" % suffix
    RUN_DIR = Path(WORK_DIR) / RUN_ID
    try:
        RUN_DIR.mkdir(parents=True, exist_ok=False); break
    except FileExistsError:
        continue
else:
    raise RuntimeError("実行先を確保できません")
ENV = {k: md.version(k) for k in (*EXPECTED_PACKAGES, "torch")}
ENV["python"] = platform.python_version()
save_json(RUN_DIR / "run_config.json", {"run_id":RUN_ID,"data":DATA_CFG,"training":TRAIN_CFG,
    "model":MODEL_ID,"revision":MODEL_REVISION,"environment":ENV})
print("保存先:", RUN_DIR)

# %% [cell] sft-data-helpers
"""Pure teacher-building helpers. Real data must be processed in Colab only."""
import hashlib
import json
import random
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


def sft_normalize(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def sft_title(title):
    return sft_normalize(title.replace("_", " "))


def sft_hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sft_json_hash(value):
    return sft_hash(json.dumps(value, ensure_ascii=False, sort_keys=True))


def existing_eval_split(title):
    return "holdout" if int(sft_hash(sft_title(title)), 16) % 5 == 0 else "tune"


def sft_partition(title, reserved_titles):
    title = sft_title(title)
    if existing_eval_split(title) == "holdout" or title in reserved_titles:
        return "excluded"
    return "dev" if int(sft_hash("sft_dev_v1:" + title), 16) % 10 == 0 else "train"


def prepare_source_pool(payload, cfg):
    # Reproduce the existing tune200 before assigning any training articles.
    tune = []
    seen = set()
    for article in payload["data"]:
        if existing_eval_split(article["title"]) != "tune":
            continue
        for paragraph in article["paragraphs"]:
            for qa in paragraph["qas"]:
                qid = str(qa["id"])
                if qid in seen:
                    raise ValueError("Duplicate JSQuAD question ID")
                seen.add(qid)
                answers = list(dict.fromkeys(a["text"] for a in qa["answers"] if sft_normalize(a["text"])))
                if not answers:
                    raise ValueError("Empty reference answers")
                tune.append({"q_id": qid, "question": qa["question"], "title": article["title"], "answers": answers})
    tune.sort(key=lambda q: (sft_hash(str(cfg["eval_seed"]) + ":" + q["q_id"]), q["q_id"]))
    fixed_eval = tune[:cfg["eval_size"]]
    if len(fixed_eval) != cfg["eval_size"]:
        raise ValueError("Not enough tune examples")
    eval_hash = sft_json_hash(fixed_eval)
    if cfg.get("expected_eval_sha256") and eval_hash != cfg["expected_eval_sha256"]:
        raise ValueError("Existing evaluation sample changed")
    reserved = {sft_title(q["title"]) for q in fixed_eval}
    # Protect exact duplicate questions even if article titles differ.
    excluded_questions = {sft_normalize(q["question"]) for q in fixed_eval}
    for article in payload["data"]:
        if existing_eval_split(article["title"]) == "holdout":
            excluded_questions.update(sft_normalize(q["question"]) for p in article["paragraphs"] for q in p["qas"])
    pool = []
    article_counts = Counter()
    for article in payload["data"]:
        split = sft_partition(article["title"], reserved)
        article_counts[split] += 1
        if split == "excluded":
            continue
        for paragraph in article["paragraphs"]:
            for qa in paragraph["qas"]:
                if sft_normalize(qa["question"]) in excluded_questions:
                    continue
                valid = []
                for answer in qa["answers"]:
                    start, text = answer["answer_start"], answer["text"]
                    if type(start) is not int or paragraph["context"][start:start + len(text)] != text:
                        raise ValueError("Original JSQuAD answer offset mismatch")
                    if text and sft_normalize(text):
                        valid.append({"text": text, "answer_start": start})
                if valid:
                    pool.append({"q_id": str(qa["id"]), "title": article["title"], "split": split,
                                 "question": qa["question"], "source_paragraph": paragraph["context"],
                                 "answers_with_offsets": valid})
    pool.sort(key=lambda q: (sft_hash(str(cfg["seed"]) + ":" + q["q_id"]), q["q_id"]))
    # Deduplicate question wording across train/dev, not just within each split.
    unique, question_seen, counts = [], set(excluded_questions), Counter({"train": 0, "dev": 0})
    for q in pool:
        key = sft_normalize(q["question"])
        if key in question_seen or counts[q["split"]] >= cfg["candidate_limits"][q["split"]]:
            continue
        unique.append(q); question_seen.add(key); counts[q["split"]] += 1
    return unique, {"reserved_eval_titles": sorted(reserved), "eval_sample_sha256": eval_hash,
                    "candidate_counts": dict(counts), "partition_version": "sft_article_v1",
                    "article_counts": {k:article_counts[k] for k in ("train", "dev", "excluded")},
                    "reserved_eval_question_hashes": sorted(sft_hash(sft_normalize(q["question"])) for q in fixed_eval)}


def source_sentence_window(q, answer):
    text, start = q["source_paragraph"], answer["answer_start"]
    end = start + len(answer["text"])
    left = max(text.rfind(mark, 0, start) for mark in ("。", "！", "？", "\n")) + 1
    endings = [i + 1 for mark in ("。", "！", "？", "\n") if (i := text.find(mark, end)) >= 0]
    return text[left:min(endings, default=len(text))], text[max(0, start - 100):min(len(text), end + 100)]


def automatic_source_match(row, match, chunk, cfg):
    """Reference-derived silver label; never claim a human semantic review."""
    if cfg.get("alignment_policy") != "auto_source_span_v1":
        raise ValueError("Automatic source-span policy is not enabled")
    if (sft_hash(row["source_paragraph"]) != match["source_paragraph_sha256"] or
        sft_hash(chunk["text"]) != match["chunk_text_sha256"] or
        chunk["chunk_id"] != match["chunk_id"] or sft_title(row["title"]) != sft_title(chunk["title"])):
        raise ValueError("Source/chunk provenance mismatch")
    answer, start = match["answer"], match["answer_start"]
    if row["source_paragraph"][start:start+len(answer)] != answer:
        raise ValueError("Original answer offset mismatch")
    sentence, window = source_sentence_window(row, {"text":answer,"answer_start":start})
    norm = sft_normalize(chunk["text"])
    needle = sft_normalize(window)
    if (len(sft_normalize(sentence)) < cfg["min_sentence_chars"] or not needle or
        sft_normalize(sentence) not in norm or norm.count(needle) != 1):
        raise ValueError("Missing or ambiguous source sentence/window")
    # Recover exact original byte-preserving character spans after normalization.
    pieces, offsets = [], []
    for i, char in enumerate(chunk["text"]):
        part = sft_normalize(char)
        pieces.append(part); offsets.extend([i] * len(part))
    if "".join(pieces) != norm:
        raise ValueError("Normalization boundary cannot be mapped unambiguously")
    pos = norm.index(needle)
    source_window_start = max(0, start - 100)
    answer_pos = pos + len(sft_normalize(row["source_paragraph"][source_window_start:start]))
    answer_norm = sft_normalize(answer)
    if not answer_norm or norm[answer_pos:answer_pos+len(answer_norm)] != answer_norm:
        raise ValueError("Reference answer position does not align in chunk")
    quote_start, quote_end = offsets[pos], offsets[pos+len(needle)-1]+1
    chunk_start, chunk_end = offsets[answer_pos], offsets[answer_pos+len(answer_norm)-1]+1
    if sft_normalize(chunk["text"][chunk_start:chunk_end]) != answer_norm:
        raise ValueError("Recovered answer span mismatch")
    result = {k:match[k] for k in ("q_id","chunk_id","answer","answer_start","source_paragraph_sha256","chunk_text_sha256")}
    result.update(alignment="auto_source_sentence_window", auto_alignment_version="sentence_window_offset_v1",
        human_reviewed=False, evidence_quote=chunk["text"][quote_start:quote_end],
        evidence_char_start=quote_start,evidence_char_end=quote_end,
        chunk_answer_start=chunk_start,chunk_answer_end=chunk_end,
        source_sentence_sha256=sft_hash(sentence),source_window_sha256=sft_hash(window))
    return result


def align_source_pool(pool, chunks, cfg, progress=None):
    by_title = defaultdict(list)
    for q in pool:
        by_title[sft_title(q["title"])].append(q)
    paragraph_norms = {q["q_id"]: sft_normalize(q["source_paragraph"]) for q in pool}
    matches = {}
    stats = Counter()
    # Stream corpus once. Never change its text, boundaries, or IDs.
    for chunk in chunks:
        stats["chunks_scanned"] += 1
        targets = by_title.get(sft_title(chunk["title"]), [])
        if not targets:
            continue
        norm = sft_normalize(chunk["text"])
        for q in targets:
            paragraph = paragraph_norms[q["q_id"]]
            full = len(paragraph) >= cfg["min_paragraph_chars"] and paragraph in norm
            answer = next((a for a in q["answers_with_offsets"] if sft_normalize(a["text"]) in norm), None)
            if answer is None:
                continue
            sentence, window = source_sentence_window(q, answer)
            partial = (len(sft_normalize(sentence)) >= cfg["min_sentence_chars"]
                       and sft_normalize(sentence) in norm and sft_normalize(window) in norm)
            if not full and not partial:
                continue
            kind = "full_source_paragraph" if full else "sentence_and_window_review_only"
            match = {"q_id": q["q_id"], "chunk_id": chunk["chunk_id"], "alignment": kind,
                     "answer": answer["text"], "answer_start": answer["answer_start"],
                     "source_paragraph_sha256": sft_hash(q["source_paragraph"]),
                     "chunk_text_sha256": sft_hash(chunk["text"])}
            if partial and not full and cfg.get("alignment_policy") == "auto_source_span_v1":
                try:
                    match = automatic_source_match(q, match, chunk, cfg)
                except ValueError:
                    stats["auto_span_rejected_pairs"] += 1
                    continue
            previous = matches.get(q["q_id"])
            key = (not full, chunk["chunk_id"])
            old_key = (previous["alignment"] != "full_source_paragraph", previous["chunk_id"]) if previous else None
            if old_key is None or key < old_key:
                matches[q["q_id"]] = match
        if progress and stats["chunks_scanned"] % 100000 == 0:
            progress(dict(stats))
    stats.update(Counter(m["alignment"] for m in matches.values()))
    stats["unmatched"] = len(pool) - len(matches)
    return matches, dict(stats)


def reviewed_source_match(row, decision, chunk, cfg):
    """Admit a partial match only after an explicit, content-bound human review."""
    for key in ("q_id", "chunk_id", "source_paragraph_sha256", "chunk_text_sha256"):
        if decision.get(key) != row[key]:
            raise ValueError("レビュー対象が変わっています: " + key)
    if decision.get("approved") is not True or decision.get("question_answer_supported") is not True:
        raise ValueError("質問と解答の支持を明示的に確認してください")
    if not str(decision.get("review_note", "")).strip():
        raise ValueError("確認した内容のメモが必要です")
    match = {k:row[k] for k in ("q_id", "chunk_id", "answer", "answer_start", "source_paragraph_sha256", "chunk_text_sha256")}
    match.update(alignment="human_reviewed_source_span", review_approved=True,
                 review_note=decision["review_note"], evidence_quote=decision.get("evidence_quote", ""),
                 review_decision_sha256=sft_json_hash(decision))
    validate_teacher_evidence(row, match, chunk, cfg)
    return match


def validate_teacher_evidence(row, match, chunk, cfg):
    if chunk["chunk_id"] != match["chunk_id"] or sft_hash(chunk["text"]) != match["chunk_text_sha256"]:
        raise ValueError("根拠チャンクのID・本文が変わっています")
    if sft_title(row["title"]) != sft_title(chunk["title"]):
        raise ValueError("記事タイトル不一致")
    if sft_hash(row["source_paragraph"]) != match["source_paragraph_sha256"]:
        raise ValueError("元の段落が変わっています")
    text, start = match["answer"], match["answer_start"]
    if row["source_paragraph"][start:start+len(text)] != text:
        raise ValueError("元の解答位置が不一致")
    if match["alignment"] == "full_source_paragraph":
        if sft_normalize(row["source_paragraph"]) not in sft_normalize(chunk["text"]):
            raise ValueError("段落全体の対応がありません")
    elif match["alignment"] == "human_reviewed_source_span":
        quote = match.get("evidence_quote", "")
        if not match.get("review_approved") or not match.get("review_note", "").strip():
            raise ValueError("レビュー記録なし")
        if not quote or quote not in chunk["text"] or sft_normalize(text) not in sft_normalize(quote):
            raise ValueError("原文引用が本文中にない、または解答を含んでいません")
        sentence, window = source_sentence_window(row, {"answer_start":start, "text":text})
        if (len(sft_normalize(sentence)) < cfg["min_sentence_chars"] or
            sft_normalize(sentence) not in sft_normalize(chunk["text"]) or
            sft_normalize(window) not in sft_normalize(chunk["text"])):
            raise ValueError("元の文・周辺部分との対応を再確認できません")
    elif match["alignment"] == "auto_source_sentence_window":
        expected = automatic_source_match(row, match, chunk, cfg)
        if any(match.get(k) != v for k,v in expected.items()):
            raise ValueError("自動対応の原文・解答位置・記録が不一致")
    else:
        raise ValueError("未承認の対応種別")


def assemble_teachers(pool, matches, fetch_chunks, negative_search, split_info, cfg):
    reserved = set(split_info["reserved_eval_titles"])
    datasets, reviews, skips = {"train": [], "dev": []}, [], Counter()
    per_title = Counter()
    fallback_ids = defaultdict(list)
    if cfg.get("negative_fallback") == "source_matched_same_partition_v1":
        for q in pool:
            if q["q_id"] in matches:
                fallback_ids[q["split"]].append(matches[q["q_id"]]["chunk_id"])
    for q in pool:
        m = matches.get(q["q_id"])
        if not m:
            skips["no_source_alignment"] += 1
            continue
        if m["alignment"] not in {"full_source_paragraph", "human_reviewed_source_span", "auto_source_sentence_window"}:
            skips["review_only_not_used_for_training"] += 1
            reviews.append({**q, **m, "approved": False, "review_note": ""})
            continue
        split, title = q["split"], sft_title(q["title"])
        if len(datasets[split]) >= cfg["example_limits"][split]:
            skips["example_limit_" + split] += 1
            continue
        if per_title[(split, title)] >= cfg["max_examples_per_article"]:
            skips["article_limit_" + split] += 1
            continue
        positive = fetch_chunks([m["chunk_id"]])[0]
        validate_teacher_evidence(q, m, positive, cfg)
        contexts = [positive]
        ids = {positive["chunk_id"]}
        fallback = list(dict.fromkeys(fallback_ids[split]))
        random.Random(cfg["seed"] + int(sft_hash(q["q_id"])[:8],16)).shuffle(fallback)
        from itertools import chain
        fallback_used = []
        evidence = m.get("evidence_quote", q["source_paragraph"])
        ranked = ((cid,False) for cid,_ in negative_search(q["question"]))
        for cid, is_fallback in chain(ranked, ((cid,True) for cid in fallback)):
            if len(contexts) >= cfg["context_top_k"]:
                break
            if cid in ids:
                continue
            candidate = fetch_chunks([cid])[0]
            if sft_partition(candidate["title"], reserved) != split:
                continue
            # Avoid a second complete copy of the source paragraph in the same input.
            if sft_normalize(evidence) in sft_normalize(candidate["text"]):
                continue
            contexts.append(candidate); ids.add(cid)
            if is_fallback:
                fallback_used.append(cid)
            if len(contexts) == cfg["context_top_k"]:
                break
        if len(contexts) != cfg["context_top_k"]:
            skips["not_enough_partition_safe_distractors"] += 1
            skips["not_enough_partition_safe_distractors_" + split] += 1
            continue
        random.Random(cfg["seed"] + int(sft_hash(q["q_id"])[:8], 16)).shuffle(contexts)
        assert all(sft_partition(c["title"], reserved) == split for c in contexts)
        datasets[split].append({"q_id": q["q_id"], "title": q["title"], "split": split,
            "question": q["question"], "contexts": contexts,
            "target": {"answer": m["answer"], "chunk_id": m["chunk_id"]},
            "provenance": m, "source_paragraph": q["source_paragraph"],
            "context_sampling": {"fallback_ids":fallback_used}})
        per_title[(split, title)] += 1
    train_titles = {sft_title(c["title"]) for r in datasets["train"] for c in r["contexts"]}
    dev_titles = {sft_title(c["title"]) for r in datasets["dev"] for c in r["contexts"]}
    assert not train_titles & dev_titles
    assert not (train_titles | dev_titles) & reserved
    return datasets, reviews, dict(skips)


def save_teacher_dataset(outdir, datasets, reviews, split_info, cfg, alignment_stats, skips):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, rows in [*datasets.items(), ("review_only", reviews)]:
        path = outdir / (name + ".jsonl")
        with path.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        paths[name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "n": len(rows)}
    reviewed_count = sum(r["provenance"]["alignment"] == "human_reviewed_source_span" for rows in datasets.values() for r in rows)
    auto_count = sum(r["provenance"]["alignment"] == "auto_source_sentence_window" for rows in datasets.values() for r in rows)
    summary = {"schema_version": "sft_teacher_v3" if auto_count else "sft_teacher_v2" if reviewed_count else "sft_teacher_v1", "config": cfg, "files": paths,
               "human_reviewed_examples": reviewed_count,
               "automatically_source_aligned_examples": auto_count,
               "alignment_stats": alignment_stats, "assembly_skips": skips,
               "positive_position_counts": {split: dict(Counter(str(next(i for i,c in enumerate(r["contexts"]) if c["chunk_id"] == r["target"]["chunk_id"])) for r in rows)) for split,rows in datasets.items()},
               "note": "Source-derived labels, with automatic and human-reviewed provenance explicitly separated; automatic alignment is not semantic verification"}
    (outdir / "dataset_manifest.json").write_text(json.dumps({**summary, "split_info": split_info}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (outdir / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def teacher_dataset_diagnostics(dataset_dir):
    """Read numeric metadata only; usable on old and new teacher datasets."""
    manifest = json.loads((Path(dataset_dir) / "dataset_manifest.json").read_text(encoding="utf-8"))
    split = manifest.get("split_info", {})
    alignment = manifest.get("alignment_stats", {})
    counts = {k: manifest.get("files", {}).get(k, {}).get("n", 0) for k in ("train", "dev", "review_only")}
    candidates = {k: split.get("candidate_counts", {}).get(k, 0) for k in ("train", "dev")}
    reasons = []
    if not any(candidates.values()) and not (counts["train"] or counts["dev"]):
        reasons.append("no_candidates_after_article_exclusion_or_deduplication")
    elif alignment.get("chunks_scanned", 0) == 0 and not (counts["train"] or counts["dev"]):
        reasons.append("no_corpus_chunks_scanned")
    elif alignment.get("full_source_paragraph", 0) == 0 and not counts["train"] and not counts["dev"]:
        reasons.append("no_full_source_paragraph_matches")
    if alignment.get("full_source_paragraph", 0) and not counts["train"] and not counts["dev"]:
        reasons.append("all_full_matches_removed_during_context_assembly")
    if not counts["train"]:
        reasons.append("empty_train_file")
    if not counts["dev"]:
        reasons.append("empty_dev_file")
    return {"files": counts, "candidate_counts": candidates,
            "article_counts": split.get("article_counts", "unavailable_in_old_dataset"),
            "alignment_stats": alignment, "assembly_skips": manifest.get("assembly_skips", {}),
            "reasons": reasons}


def require_teacher_examples(dataset_dir, minimum_train, minimum_dev):
    diagnostics = teacher_dataset_diagnostics(dataset_dir)
    n = diagnostics["files"]
    if n["train"] < minimum_train or n["dev"] < minimum_dev:
        raise RuntimeError(
            "トークン化前の教師データが不足しています。train=%d, dev=%d, review_only=%d。"
            "原因候補=%s。dataset_manifest.jsonのcandidate_counts・alignment_stats・assembly_skipsを確認してください。"
            "minimum値や出典対応条件は自動変更しません。review_onlyのapprovedを変えるだけではこの版の学習には入りません。"
            % (n["train"], n["dev"], n["review_only"], ",".join(diagnostics["reasons"]) or "nonempty_but_below_minimum")
        )
    return diagnostics


def completion_example(tokenizer, prompt, target, max_length):
    # Build from the exact inference prefix; never lose the short assistant target.
    prefix = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    completion = json.dumps(target, ensure_ascii=False, separators=(",", ":"))
    suffix = completion + tokenizer.eos_token
    prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    suffix_ids = tokenizer(suffix, add_special_tokens=False)["input_ids"]
    # Separate tokenization must equal tokenization of the concatenated chat text.
    all_ids = tokenizer(prefix + suffix, add_special_tokens=False)["input_ids"]
    if all_ids != prefix_ids + suffix_ids:
        raise ValueError("Chat prefix/completion token boundary mismatch")
    if len(all_ids) > max_length:
        return None
    if not suffix_ids or not prefix_ids:
        raise ValueError("Empty completion or prompt")
    return {"input_ids": all_ids, "attention_mask": [1] * len(all_ids),
            "labels": [-100] * len(prefix_ids) + suffix_ids}

# %% [cell] retrieval-teacher-helpers
"""Retrieval-aligned SFT teachers: inputs are the inference retrieve() top-k. Real data in Colab only."""
import hashlib
import json
from collections import Counter
from pathlib import Path

RETRIEVAL_POLICY = "retrieval_topk_same_title_answer_v1"


def jsquad_title_partitions(payload, reserved_titles):
    return {sft_title(a["title"]): sft_partition(a["title"], reserved_titles) for a in payload["data"]}


def retrieval_teacher_row(q, item, title_partitions, extra_excluded_titles, cfg):
    """Return (row, None) or (None, skip_reason). Mechanical rules only."""
    contexts = item["contexts"]
    if item["q_id"] != q["q_id"] or item["question"] != q["question"]:
        raise ValueError("Retrieval output does not match the candidate question")
    if len(contexts) != cfg["context_top_k"]:
        return None, "short_contexts"
    for c in contexts:
        title = sft_title(c["title"])
        # Keep JSQuAD articles of other partitions (dev/train, tune200, holdout, valid) out of inputs.
        if title in extra_excluded_titles or title_partitions.get(title, q["split"]) != q["split"]:
            return None, "cross_partition_context"
    own_title = sft_title(q["title"])
    for rank, c in enumerate(contexts):
        if sft_title(c["title"]) != own_title:
            continue
        text = sft_normalize(c["text"])
        answer = next((a for a in q["answers_with_offsets"] if sft_normalize(a["text"]) in text), None)
        if answer is None:
            continue
        provenance = {"q_id": q["q_id"], "chunk_id": c["chunk_id"], "answer": answer["text"],
                      "answer_start": answer["answer_start"], "alignment": cfg["alignment_policy"],
                      "target_rank": rank, "human_reviewed": False,
                      "source_paragraph_sha256": sft_hash(q["source_paragraph"]),
                      "chunk_text_sha256": sft_hash(c["text"]), "evidence_quote": c["text"]}
        row = {"q_id": q["q_id"], "title": q["title"], "split": q["split"], "question": q["question"],
               "contexts": [{"chunk_id": x["chunk_id"], "title": x["title"], "text": x["text"]} for x in contexts],
               "target": {"answer": answer["text"], "chunk_id": c["chunk_id"]},
               "provenance": provenance, "source_paragraph": q["source_paragraph"]}
        return row, None
    return None, "no_same_title_answer_in_topk"


def assemble_retrieval_teachers(pool, items, title_partitions, extra_excluded_titles, cfg):
    by_id = {item["q_id"]: item for item in items}
    datasets, skips, per_title = {"train": [], "dev": []}, Counter(), Counter()
    for q in pool:
        item = by_id.get(q["q_id"])
        if item is None:
            skips["not_retrieved"] += 1
            continue
        row, reason = retrieval_teacher_row(q, item, title_partitions, extra_excluded_titles, cfg)
        if row is None:
            skips[reason] += 1
            continue
        split, title = q["split"], sft_title(q["title"])
        if len(datasets[split]) >= cfg["example_limits"][split]:
            skips["example_limit_" + split] += 1
            continue
        if per_title[(split, title)] >= cfg["max_examples_per_article"]:
            skips["article_limit_" + split] += 1
            continue
        datasets[split].append(row)
        per_title[(split, title)] += 1
    return datasets, dict(skips)


def validate_retrieval_row(row, split, reserved_titles, title_partitions, extra_excluded_titles, cfg):
    p = row["provenance"]
    assert row["split"] == split and sft_partition(row["title"], reserved_titles) == split
    assert p["alignment"] == cfg["alignment_policy"] and p["human_reviewed"] is False
    assert sft_hash(row["source_paragraph"]) == p["source_paragraph_sha256"]
    start, answer = p["answer_start"], row["target"]["answer"]
    assert answer == p["answer"] and row["source_paragraph"][start:start + len(answer)] == answer
    assert len(row["contexts"]) == cfg["context_top_k"]
    assert len({c["chunk_id"] for c in row["contexts"]}) == len(row["contexts"])
    target = row["contexts"][p["target_rank"]]
    assert target["chunk_id"] == row["target"]["chunk_id"] == p["chunk_id"]
    assert sft_hash(target["text"]) == p["chunk_text_sha256"] and target["text"] == p["evidence_quote"]
    assert sft_title(target["title"]) == sft_title(row["title"])
    assert sft_normalize(answer) in sft_normalize(target["text"])
    for c in row["contexts"][:p["target_rank"]]:
        assert not (sft_title(c["title"]) == sft_title(row["title"]) and sft_normalize(answer) in sft_normalize(c["text"]))
    for c in row["contexts"]:
        title = sft_title(c["title"])
        assert title not in extra_excluded_titles and title_partitions.get(title, split) == split


def save_retrieval_teacher_dataset(outdir, datasets, split_info, cfg, stats, skips, title_partitions, extra_excluded_titles):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, rows in [*datasets.items(), ("review_only", [])]:
        path = outdir / (name + ".jsonl")
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        files[name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "n": len(rows)}
    summary = {"schema_version": "sft_teacher_retrieval_v1", "config": cfg, "files": files,
               "human_reviewed_examples": 0, "alignment_stats": stats, "assembly_skips": skips,
               "positive_position_counts": {s: dict(Counter(str(r["provenance"]["target_rank"]) for r in rows))
                                            for s, rows in datasets.items()},
               "note": "Inputs are the inference retrieve() top-k in rank order; rows kept only if a same-title context contains a reference answer string. Mechanical filter, not semantic verification."}
    manifest = {**summary, "split_info": split_info, "jsquad_title_partitions": title_partitions,
                "extra_excluded_titles": sorted(extra_excluded_titles)}
    (outdir / "dataset_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (outdir / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def load_retrieval_teacher_rows(dataset_dir, cfg):
    root = Path(dataset_dir)
    manifest = json.loads((root / "dataset_manifest.json").read_text(encoding="utf-8"))
    if manifest["config"] != cfg:
        raise ValueError("教師データの設定・revisionが今回の設定と一致しません")
    reserved = set(manifest["split_info"]["reserved_eval_titles"])
    partitions, extra = manifest["jsquad_title_partitions"], set(manifest["extra_excluded_titles"])
    data, questions = {}, {}
    for split in ("train", "dev"):
        raw = (root / (split + ".jsonl")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest["files"][split]["sha256"]:
            raise ValueError("教師データのSHA256不一致")
        data[split] = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line]
        assert len(data[split]) == manifest["files"][split]["n"]
        for row in data[split]:
            validate_retrieval_row(row, split, reserved, partitions, extra, cfg)
        questions[split] = {sft_normalize(r["question"]) for r in data[split]}
    assert not questions["train"] & questions["dev"]
    reserved_q = set(manifest["split_info"]["reserved_eval_question_hashes"])
    assert not {sft_hash(q) for qs in questions.values() for q in qs} & reserved_q
    assert not {sft_title(r["title"]) for r in data["train"]} & {sft_title(r["title"]) for r in data["dev"]}
    return data, manifest

# %% [cell] v11-teacher-helpers
"""v11 teachers: the reader learns to answer from the contexts of the bridge retrieval (k = 8).

hop_v1 / covered319 showed that the bridge retrieval gathers the articles (articles_all 0.66 -> 0.87)
but v9 does not answer more questions, even with the gold articles: the reader is the bottleneck.
v11 trains the reader on the same kind of input it gets at inference:

  questions  pool_v1 (auto-wiki-qa single, rule-composed hop2, JEMHopQA train without yes/no)
             + the v9 JSQuAD teacher questions (run 2611151120), all re-retrieved
  contexts   the inference retrieval (4 retrievers, RRF, rerank) + the bridge expansion
             (tools/bridge_retrieval.py, policy TEACHER_POLICY), contexts of the proxy-eval
             articles removed (and, for train rows, of the dev articles)
  gold       every evidence hop must have a chunk in the contexts; a missing one is put in place of
             the lowest-scoring non-gold context (RAFT-style). Whether it was there naturally is kept.
  target     {"answer": reference answer, "chunk_id": the best-scoring gold chunk containing it}

Mechanical rules only (rule 6.2): nothing is chosen by reading the text. Pure Python, prints nothing.
"""
import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path

try:   # local tests; in Colab article_key is a global (tools/context_selection.py is exec'd first)
    from tools.context_selection import article_key
except ImportError:
    pass

V11_POLICY = "v11_bridge_k8_gold_v1"
TEACHER_POLICY = {"k": 8, "first": 4, "qtitle": 2, "answer": 1, "llm": 1}
YES_NO_ANSWERS = {"yes", "no", "はい", "いいえ"}
SOURCES = ("hop2", "single", "jemhop", "jsquad")
SAMPLE_SIZES = {"hop2_train": 1000, "single_train": 700, "jemhop_train": None, "jsquad_train": None,
                "hop2_dev": None, "single_dev": 100, "jsquad_dev": None}


def norm(text):
    return "".join(unicodedata.normalize("NFKC", text or "").casefold().split())


def stable_hash(text):
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- questions

def _q(q_id, source, split, question, answer, title, gold_keys, gold_groups):
    return {"q_id": q_id, "source": source, "split": split, "question": question, "answers": [answer],
            "title": title, "gold_keys": list(gold_keys), "gold_groups": [[int(c) for c in g] for g in gold_groups]}


def pool_questions(pool, jsquad):
    """All candidate questions, unsampled. Returns (questions, skip reasons).

    pool:   {"single_train", "single_dev", "hop2_train", "hop2_dev", "jemhop_train"} -> rows of pool_v1
    jsquad: {"train", "dev"} -> rows of the v9 retrieval teacher
    """
    out, skips = [], Counter()
    for split in ("train", "dev"):
        for r in pool.get("single_" + split, []):
            out.append(_q("single:" + r["id"], "single", split, r["question"], r["answer"], r["title"],
                          [r["key"]], [r["chunks"]]))
        for r in pool.get("hop2_" + split, []):
            out.append(_q("hop2:" + r["id"], "hop2", split, r["question"], r["answer"], r["bridge"],
                          [r["first_key"], r["key"]], [h["chunks"] for h in r["hops"]]))
        for r in jsquad.get(split, []):
            out.append(_q("jsquad:" + r["q_id"], "jsquad", split, r["question"], r["target"]["answer"], r["title"],
                          [article_key(r["title"])], [[r["target"]["chunk_id"]]]))
    for r in pool.get("jemhop_train", []):
        if norm(r["answer"]) in YES_NO_ANSWERS:
            skips["jemhop_yes_no"] += 1     # the official yes/no answer format is unknown (as in v8)
            continue
        out.append(_q("jemhop:" + r["id"], "jemhop", "train", r["question"], r["answer"], r["keys"][-1],
                      r["keys"], [h["chunks"] for h in r["hops"]]))
    return out, dict(skips)


def sample_questions(questions, sizes, reserved):
    """Deterministic sample (sha256 of q_id). Returns (sampled, skip reasons).

    reserved: article keys of the proxy evals; questions touching them are dropped. Train questions
    touching a dev question's article are dropped too. single: one question per article.
    """
    skips = Counter()
    seen_q = set()
    kept = []
    for q in sorted(questions, key=lambda q: (q["split"] != "dev", stable_hash(q["q_id"]))):   # dev first
        nq = norm(q["question"])
        if set(q["gold_keys"]) & reserved:
            skips["eval_article"] += 1
        elif not q["question"].strip() or not norm(q["answers"][0]) or not all(q["gold_groups"]):
            skips["empty"] += 1
        elif nq in seen_q:
            skips["duplicate_question"] += 1
        else:
            seen_q.add(nq)
            kept.append(q)
    dev_keys = {k for q in kept if q["split"] == "dev" for k in q["gold_keys"]}
    out, per_article = [], set()
    groups = {}
    for q in kept:
        if q["split"] == "train" and set(q["gold_keys"]) & dev_keys:
            skips["dev_article"] += 1
            continue
        groups.setdefault("%s_%s" % (q["source"], q["split"]), []).append(q)
    for name in sorted(groups):
        limit = sizes.get(name)
        taken = 0
        for q in groups[name]:          # already in sha256 order
            if limit is not None and taken >= limit:
                break
            if q["source"] == "single":
                key = (q["split"], q["gold_keys"][0])
                if key in per_article:
                    continue
                per_article.add(key)
            out.append(q)
            taken += 1
        skips["not_sampled_" + name] = len(groups[name]) - taken
    return out, {k: v for k, v in skips.items() if v}


# ---------------------------------------------------------------- contexts

def teacher_contexts(q, first, expanded, keys, policy, blocked, gold_scored, assemble):
    """Contexts of one teacher row.

    first:       first-stage chunks with "score", rerank order
    expanded:    {article key: chunks with "score"}
    keys:        article keys by kind for bridge_retrieval.assemble
    blocked:     article keys never shown (proxy evals; dev articles for train rows)
    gold_scored: one list per gold group, the group's chunks with "score"
    Returns (contexts best-first, natural: [group present before insertion], inserted count).
    """
    first = [c for c in first if article_key(c["title"]) not in blocked]
    expanded = {k: v for k, v in expanded.items() if k not in blocked}
    ctx = assemble(first, expanded, policy, keys)
    k = policy["k"]
    gold_ids = {c["chunk_id"] for g in gold_scored for c in g}
    have = {c["chunk_id"] for c in ctx}
    natural = [any(c["chunk_id"] in have for c in g) for g in gold_scored]
    inserted = 0
    for g, present in zip(gold_scored, natural):
        if present:
            continue
        best = sorted(g, key=lambda c: (-c["score"], c["chunk_id"]))[0]
        if len(ctx) >= k:
            victims = [c for c in ctx if c["chunk_id"] not in gold_ids]
            if not victims:
                raise ValueError("no room for the gold chunk: " + q["q_id"])
            victim = min(victims, key=lambda c: (c["score"], -c["chunk_id"]))
            ctx = [c for c in ctx if c["chunk_id"] != victim["chunk_id"]]
        ctx.append(best)
        inserted += 1
    ctx = sorted(ctx, key=lambda c: (-c["score"], c["chunk_id"]))
    return ctx, natural, inserted


def pick_target(q, ctx):
    """(target chunk, answer_in_target). The best-scoring gold chunk that contains the answer; else
    the gold chunk of the hop whose article is named by the answer (comparison questions), else the
    last hop's best gold chunk. ctx is best-first."""
    answer = norm(q["answers"][0])
    gold = {c for g in q["gold_groups"] for c in g}
    hits = [c for c in ctx if c["chunk_id"] in gold and answer in norm(c["text"])]
    if hits:
        return hits[0], True
    try:
        group = q["gold_groups"][q["gold_keys"].index(article_key(q["answers"][0]))]
    except ValueError:
        group = q["gold_groups"][-1]
    return next(c for c in ctx if c["chunk_id"] in set(group)), False


def teacher_row(q, ctx, natural, inserted, policy_tag):
    target, in_target = pick_target(q, ctx)
    rank = next(i for i, c in enumerate(ctx) if c["chunk_id"] == target["chunk_id"])
    return {"q_id": q["q_id"], "source": q["source"], "split": q["split"], "title": q["title"],
            "question": q["question"], "gold_keys": q["gold_keys"],
            "contexts": [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]} for c in ctx],
            "context_keys": [article_key(c["title"]) for c in ctx],
            "target": {"answer": q["answers"][0], "chunk_id": target["chunk_id"]},
            "provenance": {"alignment": V11_POLICY, "policy": policy_tag, "target_rank": rank, "human_reviewed": False,
                           "evidence_quote": target["text"], "chunk_text_sha256": sha256_text(target["text"]),
                           "answer_in_target": in_target, "natural_gold": natural, "gold_inserted": inserted}}


def interleave(rows):
    """Round-robin over the sources (in SOURCES order) so that the first dev rows cover every source."""
    by = {s: [r for r in rows if r["source"] == s] for s in SOURCES}
    out = []
    while any(by.values()):
        for s in SOURCES:
            if by[s]:
                out.append(by[s].pop(0))
    return out


def teacher_stats(rows):
    out = {}
    for split in ("train", "dev"):
        for source in SOURCES + ("all",):
            g = [r for r in rows if r["split"] == split and (source == "all" or r["source"] == source)]
            if not g:
                continue
            p = [r["provenance"] for r in g]
            out["%s_%s" % (split, source)] = {
                "n": len(g),
                "all_gold_natural": round(sum(all(x["natural_gold"]) for x in p) / len(g), 4),
                "answer_hop_natural": round(sum(x["natural_gold"][-1] for x in p) / len(g), 4),
                "rows_with_insertion": sum(x["gold_inserted"] > 0 for x in p),
                "answer_in_target": round(sum(x["answer_in_target"] for x in p) / len(g), 4),
                "target_rank": dict(sorted(Counter(x["target_rank"] for x in p).items())),
                "distinct_articles_mean": round(sum(len(set(r["context_keys"])) for r in g) / len(g), 2),
                "chars_mean": round(sum(sum(len(c["title"]) + len(c["text"]) for c in r["contexts"]) for r in g) / len(g))}
    return out


# ---------------------------------------------------------------- save / load

def save_v11_teacher(outdir, rows, cfg, extra):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=False)
    files = {}
    data = {"train": [r for r in rows if r["split"] == "train"],
            "dev": interleave([r for r in rows if r["split"] == "dev"])}
    for split, split_rows in data.items():
        path = outdir / (split + ".jsonl")
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in split_rows), encoding="utf-8")
        files[split] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "n": len(split_rows)}
    files["review_only"] = {"sha256": None, "n": 0}
    summary = {"schema_version": "sft_teacher_v11_bridge", "config": cfg, "files": files,
               "human_reviewed_examples": 0, "stats": teacher_stats(rows),
               "source_counts": {s: dict(Counter(r["source"] for r in v)) for s, v in data.items()}, **extra,
               "note": "Inputs: inference retrieval + bridge expansion (k=8); a missing gold chunk replaces the "
                       "lowest-scoring non-gold context. Mechanical rules, not semantic verification."}
    (outdir / "dataset_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def validate_v11_row(row, split, cfg):
    p = row["provenance"]
    assert row["split"] == split and row["source"] in SOURCES
    assert p["alignment"] == cfg["alignment_policy"] == V11_POLICY and p["human_reviewed"] is False
    ids = [c["chunk_id"] for c in row["contexts"]]
    assert len(ids) == len(set(ids)) and 0 < len(ids) <= cfg["policy"]["k"]
    assert len(row["context_keys"]) == len(ids)
    for c in row["contexts"]:
        assert set(c) == {"chunk_id", "title", "text"} and type(c["chunk_id"]) is int
    target = row["contexts"][p["target_rank"]]
    assert target["chunk_id"] == row["target"]["chunk_id"]
    assert target["text"] == p["evidence_quote"] and sha256_text(target["text"]) == p["chunk_text_sha256"]
    assert set(row["target"]) == {"answer", "chunk_id"} and isinstance(row["target"]["answer"], str) and row["target"]["answer"]
    assert p["answer_in_target"] == (norm(row["target"]["answer"]) in norm(target["text"]))


def load_v11_teacher_rows(dataset_dir, cfg):
    """Rows by split, checked: sha256, counts, every row, no train/dev overlap of questions or articles."""
    root = Path(dataset_dir)
    manifest = json.loads((root / "dataset_manifest.json").read_text(encoding="utf-8"))
    if manifest["config"] != cfg:
        raise ValueError("教師データの設定が今回の設定と一致しない")
    data = {}
    for split in ("train", "dev"):
        raw = (root / (split + ".jsonl")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest["files"][split]["sha256"]:
            raise ValueError("教師データの SHA256 が一致しない: " + split)
        data[split] = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line]
        assert len(data[split]) == manifest["files"][split]["n"]
        for row in data[split]:
            validate_v11_row(row, split, cfg)
    qids = [r["q_id"] for rows in data.values() for r in rows]
    assert len(qids) == len(set(qids))
    questions = {s: {norm(r["question"]) for r in rows} for s, rows in data.items()}
    assert not questions["train"] & questions["dev"]
    dev_keys = {k for r in data["dev"] for k in r["gold_keys"]}
    for r in data["train"]:
        assert not set(r["gold_keys"]) & dev_keys and not set(r["context_keys"]) & dev_keys
    reserved = set(manifest["reserved_eval_keys"])
    for rows in data.values():
        for r in rows:
            assert not (set(r["gold_keys"]) | set(r["context_keys"])) & reserved
    return data, manifest

# %% [cell] v19-teacher-policy
# [v19 teacher policy] 教師の検査（load_v11_teacher_rows）は v19 の教師の印で行う（関数は v11 と同じ。編集不要）
V11_POLICY = V19_TEACHER_POLICY

# %% [markdown]
# ## Step 2: 配布チャンクの取得（教師の再検査用）
# 教師は教師作成ノートブックで作成済み。ここでは配布チャンクを取得し、Step 3 で教師の本文・IDと照合する。`TEACHER_DATASET_DIR` が設定されているため、v5 の出典対応による作成処理は実行されない。

# %% [cell] sft-storage
import urllib.request
import numpy as np
from huggingface_hub import snapshot_download
BM25_K1, BM25_B, BM25_TOP_K = 1.2, 0.75, 100
CHUNKS_DIR = Path(LOCAL_DATA) / "data/chunks"
INDEX_ROOT = Path(LOCAL_DATA) / "index"
# 教師データ再利用時も配布チャンクの改変を検査できるよう、本文・offsetだけは確保する。
patterns = ["data/chunks/chunks-*.jsonl", "data/ATTRIBUTION.jsonl", "data/LICENSE.md", "index/chunk_offsets.npy"]
if not TEACHER_DATASET_DIR:
    patterns.append("index/bm25-sudachi-c/*")
snapshot_download(repo_id=HF_REPO, repo_type="dataset", revision=HF_REVISION, local_dir=LOCAL_DATA,
    allow_patterns=patterns, token=os.environ["HF_TOKEN"])
CHUNK_FILES = sorted(CHUNKS_DIR.glob("chunks-*.jsonl"))
CHUNK_OFFSETS = np.load(INDEX_ROOT / "chunk_offsets.npy", mmap_mode="r")
_sft_handles = {}
def sft_get_chunks(ids):
    result = []
    for cid in ids:
        file_no, offset, length = map(int, CHUNK_OFFSETS[int(cid)])
        if file_no not in _sft_handles:
            _sft_handles[file_no] = CHUNK_FILES[file_no].open("rb")
        f = _sft_handles[file_no]; f.seek(offset)
        chunk = json.loads(f.read(length))
        assert chunk["chunk_id"] == int(cid)
        result.append(chunk)
    return result
def iter_sft_chunks():
    for i, path in enumerate(CHUNK_FILES):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)
        if (i+1) % 50 == 0:
            print("出典照合:", i+1, "/", len(CHUNK_FILES))

# %% [cell] sft-bm25-functions
# [step3.1 bm25]

_SUDACHI = None


def sudachi_tokenize(text):
    # SplitMode C で分割して辞書形にする。空白と補助記号（句読点など）は除く
    global _SUDACHI
    from sudachipy import Dictionary, Tokenizer
    if _SUDACHI is None:
        _SUDACHI = Dictionary().create()
    return [m.dictionary_form() for m in _SUDACHI.tokenize(text, Tokenizer.SplitMode.C)
            if m.part_of_speech()[0] not in {"空白", "補助記号"}]


class BM25:
    def __init__(self, path, k1=BM25_K1, b=BM25_B):
        z = np.load(os.path.join(path, "bm25_tf.npz"))
        self.indptr, self.indices = z["indptr"], z["indices"]
        tf = z["data"].astype(np.float32)
        doclen = np.load(os.path.join(path, "bm25_doclen.npy")).astype(np.float32)
        with open(os.path.join(path, "bm25_vocab.txt")) as f:
            self.vocab = {t: i for i, t in enumerate(f.read().split("\n")[:-1])}
        n = len(doclen)
        df = np.diff(self.indptr)
        idf = np.maximum(np.log((n - df + 0.5) / (df + 0.5)), 1e-6).astype(np.float32)
        norm = k1 * (1 - b + b * doclen / doclen.mean())
        term = np.repeat(np.arange(len(df), dtype=np.int32), df)   # 各要素がどの語か
        self.weights = idf[term] * tf * (k1 + 1) / (tf + norm[self.indices])
        self.n = n

    def search(self, query, k=BM25_TOP_K):
        # 戻り値: [(chunk_id, スコア), ...] をスコアの高い順に
        terms = {self.vocab[t] for t in sudachi_tokenize(query) if t in self.vocab}
        if not terms:
            return []
        scores = np.zeros(self.n, dtype=np.float32)
        for j in terms:
            s, e = self.indptr[j], self.indptr[j + 1]
            scores[self.indices[s:e]] += self.weights[s:e]
        k = min(k, int((scores > 0).sum()))
        if k == 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        return [(int(d), float(scores[d])) for d in sorted(top.tolist(), key=lambda d: (-scores[d], d))]

# %% [cell] sft-build-data
if not TEACHER_DATASET_DIR:
    url = "https://raw.githubusercontent.com/yahoojapan/JGLUE/" + JSQUAD_REVISION + "/datasets/jsquad-v1.3/train-v1.3.json"
    with urllib.request.urlopen(url, timeout=120) as response:
        raw = response.read()
    assert hashlib.sha256(raw).hexdigest() == JSQUAD_SHA256
    source_payload = json.loads(raw); del raw
    source_pool, split_info = prepare_source_pool(source_payload, DATA_CFG)
    del source_payload
    print("候補数:", split_info["candidate_counts"])
    print("記事分割:", split_info["article_counts"])
    source_matches, alignment_stats = align_source_pool(source_pool, iter_sft_chunks() if source_pool else (), DATA_CFG)
    print("出典対応:", alignment_stats)
    index_cfg = json.loads((INDEX_ROOT / "bm25-sudachi-c/index_config.json").read_text())
    assert index_cfg["status"] == "complete"
    sft_bm25 = None
    if any(m["alignment"] in {"full_source_paragraph", "auto_source_sentence_window"} for m in source_matches.values()):
        sft_bm25 = BM25(str(INDEX_ROOT / "bm25-sudachi-c"))
    teacher_data, review_rows, assembly_skips = assemble_teachers(source_pool, source_matches,
        sft_get_chunks, lambda q: sft_bm25.search(q, k=100) if sft_bm25 is not None else [], split_info, DATA_CFG)
    TEACHER_DATASET_DIR = str(RUN_DIR / "dataset")
    dataset_summary = save_teacher_dataset(TEACHER_DATASET_DIR, teacher_data, review_rows,
        split_info, DATA_CFG, alignment_stats, assembly_skips)
    del sft_bm25, source_pool, source_matches, teacher_data, review_rows
    gc.collect()
    print(json.dumps(dataset_summary, ensure_ascii=False, indent=2))
print("教師データ:", TEACHER_DATASET_DIR)
diagnostics = teacher_dataset_diagnostics(TEACHER_DATASET_DIR)
print("教師データ診断:", json.dumps(diagnostics, ensure_ascii=False, indent=2))
save_json(RUN_DIR / "teacher_diagnostics.json", diagnostics)
if (diagnostics["files"]["train"] < TRAIN_CFG["min_train_examples"] or
    diagnostics["files"]["dev"] < TRAIN_CFG["min_dev_examples"]):
    print("自動採用の教師が不足しています。creation_reportと除外理由を確認してください。学習はStep 3の件数検査で停止します。")

# %% [markdown]
# ## Step 3: 教師データを再検査・トークン化
# 入力は元のanswer_prompt。教師のJSON出力と終了トークンだけを学習し、長い入力は切り捨てず除外します。

# %% [cell] sft-original-prompt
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

PROMPT_SOURCE = 'def answer_prompt(question, contexts):\n    context_text = "\\n\\n".join("[chunk_id=%d] %s\\n%s" % (c["chunk_id"], c["title"], c["text"]) for c in contexts)\n    return (\n        "次の資料だけを根拠に質問に答えてください。資料から答えを確定できない場合は"\n        "answer を「資料からは特定できません」、chunk_id を null としてください。\\n"\n        "回答の説明は含めず、JSONだけを返してください。キーは answer と chunk_id の2つです。"\n        "answer は短い回答文字列、chunk_id は回答の根拠として最も直接的な資料の chunk_id(整数)を1つだけにしてください。\\n"\n        \'形式: {"answer":"回答文字列","chunk_id":整数}\\n\\n\'\n        "資料:\\n" + context_text + "\\n\\n質問: " + question\n    )\n'
PROMPT_SHA256 = hashlib.sha256(PROMPT_SOURCE.encode()).hexdigest()
save_json(RUN_DIR / "prompt_config.json", {"answer_prompt_source":PROMPT_SOURCE,"prompt_sha256":PROMPT_SHA256})

# %% [cell] sft-runtime-functions
"""Runtime helpers embedded in the standalone SFT notebook; execute in Colab."""
import gc
import json
import math
from pathlib import Path


def load_teacher_rows(dataset_dir, cfg):
    root = Path(dataset_dir)
    manifest = json.loads((root / "dataset_manifest.json").read_text(encoding="utf-8"))
    if manifest["config"] != cfg:
        raise ValueError("教師データの設定・revisionが今回の設定と一致しません")
    data = {}
    for split in ("train", "dev"):
        raw = (root / (split + ".jsonl")).read_bytes()
        if __import__("hashlib").sha256(raw).hexdigest() != manifest["files"][split]["sha256"]:
            raise ValueError("教師データのSHA256不一致")
        data[split] = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line]
        assert len(data[split]) == manifest["files"][split]["n"]
    reserved = set(manifest["split_info"]["reserved_eval_titles"])
    title_sets, question_sets = {}, {}
    for split, rows in data.items():
        title_sets[split] = set()
        question_sets[split] = set()
        for row in rows:
            assert row["split"] == split
            assert sft_partition(row["title"], reserved) == split
            assert sft_hash(row["source_paragraph"]) == row["provenance"]["source_paragraph_sha256"]
            assert row["target"]["answer"] == row["provenance"]["answer"]
            start = row["provenance"]["answer_start"]
            assert row["source_paragraph"][start:start+len(row["target"]["answer"])] == row["target"]["answer"]
            selected = [c for c in row["contexts"] if c["chunk_id"] == row["target"]["chunk_id"]]
            assert len(selected) == 1
            validate_teacher_evidence(row, row["provenance"], selected[0], cfg)
            for c in row["contexts"]:
                assert sft_partition(c["title"], reserved) == split
                title_sets[split].add(sft_title(c["title"]))
            question_sets[split].add(sft_normalize(row["question"]))
    assert not title_sets["train"] & title_sets["dev"]
    assert not question_sets["train"] & question_sets["dev"]
    reserved_q = set(manifest["split_info"]["reserved_eval_question_hashes"])
    assert not {sft_hash(q) for qs in question_sets.values() for q in qs} & reserved_q
    return data, manifest


def encode_teacher_rows(rows, tokenizer, max_length, max_new_tokens):
    encoded, kept, skipped = [], [], 0
    for row in rows:
        sample = completion_example(tokenizer, answer_prompt(row["question"], row["contexts"]), row["target"], max_length)
        if sample is None or sample["labels"].count(-100) + max_new_tokens > max_length:
            skipped += 1
            continue
        encoded.append(sample); kept.append(row)
    return encoded, kept, skipped


def make_sft_collator(tokenizer):
    import torch
    def collate(rows):
        n = max(len(r["input_ids"]) for r in rows)
        result = {"input_ids": [], "attention_mask": [], "labels": []}
        for row in rows:
            padding = n - len(row["input_ids"])
            result["input_ids"].append(row["input_ids"] + [tokenizer.pad_token_id] * padding)
            result["attention_mask"].append(row["attention_mask"] + [0] * padding)
            result["labels"].append(row["labels"] + [-100] * padding)
        return {k: torch.tensor(v, dtype=torch.long) for k,v in result.items()}
    return collate


def make_completion_trainer_class():
    import torch
    from transformers import Trainer
    class CompletionTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs["labels"]
            positions = (labels != -100).nonzero(as_tuple=False)
            if not positions.numel():
                raise ValueError("教師トークンがありません")
            # Qwen's large vocabulary makes prompt-position logits expensive.
            # Keep the predecessor of the first supervised token through the end;
            # the shifted cross entropy still covers every assistant target token.
            first = int(positions[:, 1].min())
            start = max(0, first - 1)
            outputs = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                            use_cache=False, logits_to_keep=labels.shape[1] - start)
            logits = outputs.logits[:, :-1, :].contiguous().float()
            targets = labels[:, start+1:].contiguous()
            assert logits.shape[:2] == targets.shape
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                                       targets.reshape(-1), ignore_index=-100)
            if not torch.isfinite(loss):
                raise FloatingPointError("SFT loss is non-finite")
            return (loss, outputs) if return_outputs else loss
    return CompletionTrainer


def sft_dev_generation(model, tokenizer, rows, output_dir, variant, max_new_tokens):
    import torch
    from collections import Counter
    model.eval()
    path = Path(output_dir) / ("dev_" + variant + "_predictions.jsonl")
    counts = Counter()
    def f1(p, g):
        p, g = sft_normalize(p), sft_normalize(g)
        return 2 * sum((Counter(p) & Counter(g)).values()) / (len(p) + len(g)) if p and g else float(p == g)
    char_f1_sum = 0.0
    with path.open("w", encoding="utf-8") as stream:
        for i, row in enumerate(rows):
            messages = [{"role":"user", "content":answer_prompt(row["question"], row["contexts"])}]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(next(model.parameters()).device)
            with torch.inference_mode():
                output = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens,
                                        repetition_penalty=1.0, use_cache=True,
                                        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
            generated = output[0, inputs["input_ids"].shape[1]:]
            raw = tokenizer.decode(generated, skip_special_tokens=True)
            try:
                parsed = json.loads(raw)
                valid = isinstance(parsed, dict) and set(parsed) == {"answer", "chunk_id"} and isinstance(parsed["answer"], str)
                cid = parsed.get("chunk_id") if isinstance(parsed, dict) else None
                answer = parsed["answer"] if valid else ""
            except ValueError:
                parsed, valid, cid, answer = None, False, None, ""
            allowed = {c["chunk_id"] for c in row["contexts"]}
            schema_valid = valid and (cid is None or type(cid) is int and cid in allowed)
            em = sft_normalize(answer) == sft_normalize(row["target"]["answer"])
            # This conservative source proxy requires the full QA paragraph.
            cited = next((c for c in row["contexts"] if type(cid) is int and c["chunk_id"] == cid), None)
            evidence = (row["provenance"]["evidence_quote"] if "evidence_quote" in row["provenance"]
                        else row["source_paragraph"])
            source_hit = bool(cited and sft_normalize(evidence) in sft_normalize(cited["text"]))
            counts.update(n=1, normalized_em=int(em), json_parse_success=int(parsed is not None),
                          schema_valid=int(schema_valid), source_evidence_hit=int(source_hit),
                          joint_source_proxy=int(em and source_hit), null_chunk=int(cid is None),
                          generation_limit=int(len(generated) >= max_new_tokens and int(generated[-1]) != tokenizer.eos_token_id))
            char_f1_sum += f1(answer, row["target"]["answer"])
            stream.write(json.dumps({"q_id":row["q_id"], "raw":raw, "normalized_em":em,
                         "source_evidence_hit":source_hit, "output_tokens":len(generated)}, ensure_ascii=False) + "\n")
            stream.flush()
            if (i+1) % 10 == 0:
                print("dev", variant, i+1, "/", len(rows))
    n = counts["n"]
    result = {"n":n, **{k:counts[k]/n if n else None for k in ("normalized_em", "json_parse_success", "schema_valid",
            "source_evidence_hit", "joint_source_proxy", "null_chunk", "generation_limit")},
            "char_f1":char_f1_sum/n if n else None,
            "note":"Source-aligned development examples, Transformers greedy without JSON grammar; not fixed tune200 or official score"}
    (Path(output_dir)/("dev_"+variant+"_summary.json")).write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result

# %% [cell] sft-tokenize
# Inspect data before downloading a tokenizer or loading any model.
teacher_rows, teacher_manifest = load_v11_teacher_rows(TEACHER_DATASET_DIR, DATA_CFG)
print("トークン化前:", {k:len(v) for k,v in teacher_rows.items()})
print("教師データ診断:", json.dumps(teacher_dataset_diagnostics(TEACHER_DATASET_DIR), ensure_ascii=False, indent=2))
require_teacher_examples(TEACHER_DATASET_DIR, TRAIN_CFG["min_train_examples"], TRAIN_CFG["min_dev_examples"])
import torch
from transformers import AutoTokenizer, set_seed
set_seed(TRAIN_CFG["seed"])
if not torch.cuda.is_available():
    raise RuntimeError("GPUランタイムが必要です。L4を推奨します")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, trust_remote_code=False)
if tokenizer.eos_token is None:
    raise RuntimeError("終了トークンがありません")
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"
# Recheck original context bytes against the pinned downloaded corpus.
for split_rows in teacher_rows.values():
    for row in split_rows:
        current = [{k: c[k] for k in ("chunk_id", "title", "text")} for c in sft_get_chunks([c["chunk_id"] for c in row["contexts"]])]
        assert current == row["contexts"], "配布チャンクの本文・IDが変わっています"
encoded, retained, token_skips = {}, {}, {}
for split in ("train", "dev"):
    encoded[split], retained[split], token_skips[split] = encode_teacher_rows(teacher_rows[split], tokenizer,
        TRAIN_CFG["max_length"], TRAIN_CFG["max_new_tokens"])
print("トークン化後:", {k:len(v) for k,v in encoded.items()}, "長さによる除外:", token_skips)
save_json(RUN_DIR / "tokenization_summary.json", {"before":{k:len(v) for k,v in teacher_rows.items()},
    "n":{k:len(v) for k,v in encoded.items()},"skipped":token_skips})
if len(encoded["train"]) < TRAIN_CFG["min_train_examples"] or len(encoded["dev"]) < TRAIN_CFG["min_dev_examples"]:
    raise RuntimeError("長さ条件によって教師が不足しました。tokenization_summary.jsonのbefore/n/skippedを確認してください。max_lengthは入力と生成上限の両方を含みます")

# %% [markdown]
# ## Step 4: モデル・LoRAと学習前チェック
# L4ではbf16、T4ではfp16。テキスト層のLinearだけにLoRAを付け、画像層は固定します。

# %% [cell] sft-model
from transformers import Qwen3_5ForConditionalGeneration, TrainingArguments, TrainerCallback
from peft import LoraConfig, get_peft_model
TRAIN_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
model = Qwen3_5ForConditionalGeneration.from_pretrained(MODEL_ID, revision=MODEL_REVISION,
    dtype=TRAIN_DTYPE, attn_implementation="sdpa", trust_remote_code=False).to("cuda")
model.config.use_cache = False
if hasattr(model.config, "text_config"):
    model.config.text_config.use_cache = False
target_modules = [name for name,module in model.named_modules()
                  if isinstance(module, torch.nn.Linear) and ".language_model." in name
                  and not name.endswith("lm_head")]
if not target_modules:
    raise RuntimeError("言語層のLoRA対象が見つかりません。モデル構造を確認してください")
lora_config = LoraConfig(r=TRAIN_CFG["lora_r"], lora_alpha=TRAIN_CFG["lora_alpha"],
    lora_dropout=TRAIN_CFG["lora_dropout"], target_modules=target_modules, bias="none",
    task_type="CAUSAL_LM", revision=MODEL_REVISION)
model = get_peft_model(model, lora_config)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
model.enable_input_require_grads()
trainable = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
assert trainable and all("lora_" in n and "visual" not in n for n,p in trainable)
model.print_trainable_parameters()
save_json(RUN_DIR / "lora_targets.json", target_modules)
collator = make_sft_collator(tokenizer)
CompletionTrainer = make_completion_trainer_class()
signature = {"model":MODEL_ID,"revision":MODEL_REVISION,"prompt_sha256":PROMPT_SHA256,
    "teacher_files":teacher_manifest["files"],"training":TRAIN_CFG,"dtype":str(TRAIN_DTYPE)}
if RESUME_FROM_CHECKPOINT:
    saved = json.loads((Path(RESUME_FROM_CHECKPOINT)/"sft_provenance.json").read_text())
    assert saved == signature, "checkpointの学習データ・設定が一致しません"
class SFTProvenanceCallback(TrainerCallback):
    def on_save(self, args, state, control, **kwargs):
        save_json(Path(args.output_dir)/("checkpoint-%d" % state.global_step)/"sft_provenance.json", signature)
training_args = TrainingArguments(output_dir=str(RUN_DIR/"checkpoints"),
    num_train_epochs=TRAIN_CFG["epochs"], learning_rate=TRAIN_CFG["learning_rate"],
    per_device_train_batch_size=TRAIN_CFG["micro_batch_size"], per_device_eval_batch_size=1,
    gradient_accumulation_steps=TRAIN_CFG["gradient_accumulation_steps"],
    weight_decay=TRAIN_CFG["weight_decay"], warmup_ratio=TRAIN_CFG["warmup_ratio"],
    lr_scheduler_type="linear", max_grad_norm=TRAIN_CFG["max_grad_norm"],
    bf16=TRAIN_DTYPE==torch.bfloat16, fp16=TRAIN_DTYPE==torch.float16,
    gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant":False},
    eval_strategy="epoch", save_strategy="steps", save_steps=25, save_total_limit=2,
    logging_steps=5, report_to="none", push_to_hub=False,
    optim="adamw_torch", seed=TRAIN_CFG["seed"], data_seed=TRAIN_CFG["seed"],
    remove_unused_columns=False, label_names=["labels"], dataloader_num_workers=0)
trainer = CompletionTrainer(model=model, args=training_args,
    train_dataset=encoded["train"], eval_dataset=encoded["dev"],
    data_collator=collator, processing_class=tokenizer, callbacks=[SFTProvenanceCallback()])
trainer.model_accepts_loss_kwargs = False
model.train()
smoke = {k:v.to("cuda") for k,v in collator([encoded["train"][0]]).items()}
smoke_loss = trainer.compute_loss(model, smoke)
smoke_loss.backward()
assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for _,p in trainable)
model.zero_grad(set_to_none=True)
print("forward/backward確認済み。loss:", float(smoke_loss.detach()))
del smoke, smoke_loss
gc.collect(); torch.cuda.empty_cache()
DEV_ROWS = retained["dev"][:TRAIN_CFG["dev_generation_size"]]
before_summary = sft_dev_generation(model, tokenizer, DEV_ROWS, RUN_DIR, "before", TRAIN_CFG["max_new_tokens"])

# %% [markdown]
# ## Step 5: LoRA SFT・保存・同じdevで比較
# 学習前後で同じ資料と生成条件を使います。ここでの低いlossだけを採用判断には使いません。

# %% [cell] sft-train
train_start = time.time()
train_result = trainer.train(resume_from_checkpoint=RESUME_FROM_CHECKPOINT or None)
elapsed = time.time() - train_start
ADAPTER_DIR = RUN_DIR / "adapter"
trainer.model.save_pretrained(ADAPTER_DIR, safe_serialization=True)
tokenizer.save_pretrained(ADAPTER_DIR)
save_json(ADAPTER_DIR / "sft_provenance.json", signature)
save_json(RUN_DIR / "training_metrics.json", {"metrics":train_result.metrics,"seconds":elapsed})
after_summary = sft_dev_generation(trainer.model, tokenizer, DEV_ROWS, RUN_DIR, "after", TRAIN_CFG["max_new_tokens"])
save_json(RUN_DIR / "sft_summary.json", {"run_id":RUN_ID,"model":MODEL_ID,"revision":MODEL_REVISION,
    "prompt_sha256":PROMPT_SHA256,"n_train":len(encoded["train"]),"n_dev":len(encoded["dev"]),
    "before":before_summary,"after":after_summary,
    "delta":{k:after_summary[k]-before_summary[k] for k in ("normalized_em","char_f1","source_evidence_hit","joint_source_proxy","schema_valid")},
    "training_seconds":elapsed,"note":"出典対応済みdevの開発診断。公式・固定tune200とは異なる"})
print("adapter:", ADAPTER_DIR)

# %% [markdown]
# ## Step 6: vLLM用のマージモデルを保存
# アダプターのみの対応状況に依存せず、学習済み重みをローカルモデルとして検証できます。公式提出は生成しません。

# %% [cell] sft-export
if EXPORT_MERGED_MODEL:
    MERGED_MODEL_DIR = RUN_DIR / "merged_model"
    merged = trainer.model.merge_and_unload(safe_merge=True)
    merged = merged.to(dtype=torch.float16)
    merged.save_pretrained(MERGED_MODEL_DIR, safe_serialization=True, max_shard_size="2GB")
    tokenizer.save_pretrained(MERGED_MODEL_DIR)
    save_json(MERGED_MODEL_DIR / "sft_provenance.json", signature)
    print("MERGED_MODEL_DIR =", repr(str(MERGED_MODEL_DIR)))
print("次の検証: 元のプロンプト・4Retriever各100・統合/リランク200・context5を維持。")
print("固定tune200をvLLMの同じ構造化出力設定で比較し、設定確定後にholdoutで確認。")
print("モデル指定のみDriveのmerged_modelパスへ変更し、ローカルモデルのrevisionはNoneにする。")
print("出力のanswer/chunk_idを評価。既存の公式提出形式への変換処理は維持する。")
