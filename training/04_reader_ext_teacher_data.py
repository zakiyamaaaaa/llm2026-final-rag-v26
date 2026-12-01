# runner-job: pC1_reader_teacher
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
# # Pillar C1: 拡張プール pool_v2 × v19 実績検索（ベース Ruri・見出しなし・TitleMatcher）で読み手教師＋DPOプールを作成（runner ジョブ）
#
# `pool_v2` から、合成2段（hop2 1,850）・比較2段（comp2 340）・JEMHopQA（全件、YES/NO除く）・1記事（single 1,000）
# の計約 3,310 問（＋dev 約 290 問）を SFT 用に、さらに完全非重複の約 1,220 問（hop2 525・comp2 96・single 600）を
# On-policy DPO 用（`dpo_pool.jsonl`）に抽出する。
# 検索は v19 公式（0.65781）と完全同一（ベース `cl-nagoya/ruri-v3-reranker-310m`・見出しなし・`TitleMatcher`・`batch_size=8`・
# `k8-f4-q2-l2`・`para_select=title`）で資料 8 件を作成し、欠けた根拠チャンクのみ入れ替える（RAFT 方式）。
# 保存先: `LLM講座最終コンペ_sft/pC1_reader_data_v1/`。公式の質問は読まない。

# %% [cell] pC1-01
# [pC1 fast_resume] 保存済み1段目 (pC1_reader_data/retrieval_metrics_per_question.json) を再利用し、200問ごとチェックポイント付きで教師＆DPOプールを作成
import hashlib, json, os, shutil, time, types
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

try:
    from google.colab import drive, userdata
    drive.mount("/content/drive", force_remount=False)
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
except ImportError:
    pass

DRIVE_ROOT = "/content/drive/MyDrive"
HF_REPO = "bumbuboon/llm-course-final-2026"
HF_REVISION = "e8041a0494e1583fac9eac42699df44619cf84a3"
LOCAL_DATA = "/content/rag_data"
CHUNKS_DIR = LOCAL_DATA + "/data/chunks"
OFFSETS_PATH = LOCAL_DATA + "/index/chunk_offsets.npy"
POOL_V2_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_sft/pools/pool_v2"
SAVED_FS_PATH = DRIVE_ROOT + "/LLM講座最終コンペ_sft/pC1_reader_data/retrieval_metrics_per_question.json"
PC1_OUT_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_sft/pC1_reader_data_v1"
CKPT_PATH = os.path.join(PC1_OUT_DIR, "_ckpt.jsonl")

if os.path.isfile(os.path.join(PC1_OUT_DIR, "manifest.json")):
    raise FileExistsError("完成済みの保存先がすでにある（上書き防止）: " + PC1_OUT_DIR)
if not os.path.isfile(SAVED_FS_PATH):
    raise FileNotFoundError("保存済み1段目結果が見つからない: " + SAVED_FS_PATH)

exec(compile('"""How to pick the LLM contexts from the reranked candidates (retrieval side only).\n\nThe base pipeline takes the top CONTEXT_TOP_K chunks after reranking. For questions that need two\narticles, the second article is often in the 200 candidates but not in the top 5 (hop_v1:\narticles_all 0.658 in the top 5 vs 0.983 in the 200 candidates). These policies change only which\nreranked chunks are passed on; the order passed to the LLM stays the rerank order.\n\nPolicy keys:\n  k                 number of contexts (int >= 1)\n  max_per_article   at most this many chunks of one article (None = no cap); if the cap leaves fewer\n                    than k chunks, the skipped chunks fill the rest in rerank order\n  title_boost       True: articles whose title appears in the question get their best-ranked chunk\n                    first (at most max_boost articles), then the rest as above\n  max_boost         limit for title_boost (default 3)\n\nNo text is printed. Pure Python; used both locally (tests) and embedded in Colab notebooks.\n"""\nimport re\nimport unicodedata\n\nDEFAULT_POLICY = {"k": 5, "max_per_article": None, "title_boost": False, "max_boost": 3}\n_PAREN = re.compile(r"[\\(（][^()（）]*[\\)）]\\s*$")\n_SPACE = re.compile(r"\\s+")\n\n\ndef norm_text(s):\n    return _SPACE.sub("", unicodedata.normalize("NFKC", s or "")).lower()\n\n\ndef article_key(title):\n    """Identity of an article: the normalized chunk title."""\n    return norm_text(title)\n\n\ndef title_surface(title):\n    """The part of a title that can appear in a question: without a trailing parenthetical."""\n    return norm_text(_PAREN.sub("", unicodedata.normalize("NFKC", title or "")))\n\n\ndef check_policy(policy):\n    p = {**DEFAULT_POLICY, **(policy or {})}\n    unknown = set(p) - set(DEFAULT_POLICY)\n    if unknown:\n        raise ValueError("unknown policy keys: %s" % sorted(unknown))\n    if type(p["k"]) is not int or p["k"] < 1:\n        raise ValueError("policy k must be a positive int")\n    if p["max_per_article"] is not None and (type(p["max_per_article"]) is not int or p["max_per_article"] < 1):\n        raise ValueError("policy max_per_article must be None or a positive int")\n    if type(p["title_boost"]) is not bool:\n        raise ValueError("policy title_boost must be True or False")\n    if type(p["max_boost"]) is not int or p["max_boost"] < 1:\n        raise ValueError("policy max_boost must be a positive int")\n    return p\n\n\ndef policy_tag(policy):\n    p = check_policy(policy)\n    cap = "n" if p["max_per_article"] is None else str(p["max_per_article"])\n    tag = "k%d-c%s-t%d" % (p["k"], cap, int(p["title_boost"]))\n    return tag + ("-b%d" % p["max_boost"] if p["title_boost"] and p["max_boost"] != 3 else "")\n\n\ndef boosted_articles(question, titles, max_boost=3):\n    """Article keys whose title surface appears in the question, longest first.\n\n    A matched surface that is part of a longer matched surface is dropped (e.g. a short title\n    inside a longer one). Surfaces shorter than 2 characters are ignored.\n    """\n    q = norm_text(question)\n    surfaces = {}\n    for t in titles:\n        s = title_surface(t)\n        if len(s) >= 2 and s in q:\n            surfaces.setdefault(s, set()).add(article_key(t))\n    kept = [s for s in surfaces if not any(s != o and s in o for o in surfaces)]\n    kept.sort(key=lambda s: (-len(s), q.find(s)))\n    out = []\n    for s in kept:\n        for key in sorted(surfaces[s]):\n            if key not in out:\n                out.append(key)\n    return out[:max_boost]\n\n\ndef select_indices(question, titles, policy):\n    """titles: chunk titles in rerank order. Returns selected positions, in rerank order."""\n    p = check_policy(policy)\n    k, cap = min(p["k"], len(titles)), p["max_per_article"]\n    keys = [article_key(t) for t in titles]\n    chosen, count = [], {}\n\n    def take(i):\n        chosen.append(i)\n        count[keys[i]] = count.get(keys[i], 0) + 1\n\n    if p["title_boost"]:\n        for key in boosted_articles(question, titles, p["max_boost"]):\n            if len(chosen) >= k:\n                break\n            take(keys.index(key))\n    for i in range(len(titles)):\n        if len(chosen) >= k:\n            break\n        if i in chosen or (cap is not None and count.get(keys[i], 0) >= cap):\n            continue\n        take(i)\n    for i in range(len(titles)):   # the cap left too few: fill with the skipped chunks\n        if len(chosen) >= k:\n            break\n        if i not in chosen:\n            take(i)\n    return sorted(chosen)\n\n\ndef select_contexts(question, ranked, policy):\n    """ranked: dicts with at least \'title\', in rerank order. Returns the chosen dicts in rerank order."""\n    return [ranked[i] for i in select_indices(question, [c["title"] for c in ranked], policy)]\n\n\ndef policy_grid(ks=(5, 7, 10), caps=(None, 2, 1), boosts=(False, True)):\n    return [check_policy({"k": k, "max_per_article": c, "title_boost": b}) for k in ks for c in caps for b in boosts]\n', "tools/context_selection.py", "exec"), globals())
_BR = {"__name__": "bridge_retrieval", "article_key": article_key, "norm_text": norm_text, "title_surface": title_surface}
exec(compile('"""Corpus-wide article expansion for multi-article questions (retrieval side only).\n\nhop_v1 showed that the answer string reaches the top-5 contexts for only 44% of the questions, and\nthat picking among the 200 reranked candidates (tools/hop_context.py) gathers the articles but often\nnot the chunk that holds the needed fact. This module reaches articles in the whole corpus instead:\n\n  qtitle  articles whose title appears in the question (comparison questions, first hop)\n  link    articles whose title appears in the top first-stage chunks (title links)\n  answer  the article named by a first answer of the reader (Iter-RetGen idea)\n  llm     the article named by the LLM when asked what to look up next (agentic search,\n          public Q&A #39 / #60: allowed in the retrieval stage)\n  oracle  (evaluation only) the articles of the gold derivations, to measure the ceiling\n\nEvery chunk of a reached article (up to a cap) is scored by the same reranker with the original\nquestion, so first-stage and expanded chunks are comparable; each article contributes its best\n`per_article` chunks. Contexts are passed to the LLM best score first.\n\nRules kept: chunks are read as they are (no edit, no split); the LLM output is used only to choose\nwhat to search, never put into the contexts. Pure Python, prints no text.\n"""\nimport json\nimport re\nimport unicodedata\n\ntry:   # local tests; in Colab these names are already globals (tools/context_selection.py is exec\'d first)\n    from tools.context_selection import article_key, norm_text, title_surface\nexcept ImportError:\n    pass\n\n_NUMERIC = re.compile(r"^[0-9０-９年月日世紀代\\-‐–—~〜.,%％]+$")\n_QUOTES = "「」『』\\"\'“”‘’()（）[]【】"\nBRIDGE_KEYS = ("qtitle", "link", "answer", "llm", "oracle")\nPOLICY_DEFAULT = {"k": 5, "first": 5, "qtitle": 0, "link": 0, "link_from": 2, "answer": 0, "llm": 0, "oracle": 0,\n                  "per_article": 1}\n\n\n# ---------------------------------------------------------------- article index\n\ndef build_article_index(pairs):\n    """pairs: iterable of (chunk_id, title).\n\n    Returns {"chunks": {article_key: sorted chunk ids}, "titles": {article_key: first title seen}}.\n    """\n    chunks, titles = {}, {}\n    for cid, title in pairs:\n        key = article_key(title)\n        chunks.setdefault(key, []).append(int(cid))\n        titles.setdefault(key, title)\n    for ids in chunks.values():\n        ids.sort()\n    return {"chunks": chunks, "titles": titles}\n\n\ndef subject_article(subject, index, matcher):\n    """Article key of a JEMHopQA derivation subject (evaluation only): exact title, else the surface."""\n    key = article_key((subject or "").replace("_", " "))\n    if key in index["chunks"]:\n        return key\n    found = matcher.resolve(subject)\n    return found[0] if found else None\n\n\ndef iter_chunk_titles(paths):\n    """(chunk_id, title) for every line of the chunk files, in file order."""\n    for path in paths:\n        with open(path, encoding="utf-8") as stream:\n            for line in stream:\n                chunk = json.loads(line)\n                yield chunk["chunk_id"], chunk["title"]\n\n\nclass TitleMatcher:\n    """Finds corpus article titles inside a text: longest surface first, a match hides its span.\n\n    titles: {article_key: original title} (one representative title per article). Surfaces shorter\n    than min_chars or made only of digits/date characters are ignored (years are articles too, but\n    they link almost every chunk).\n    """\n\n    def __init__(self, titles, min_chars=2, max_chars=40):\n        self.surfaces = {}\n        for key, title in titles.items():\n            s = title_surface(title)\n            if min_chars <= len(s) <= max_chars and not _NUMERIC.match(s):\n                self.surfaces.setdefault(s, set()).add(key)\n        self.lengths = sorted({len(s) for s in self.surfaces}, reverse=True)\n\n    def find(self, text, limit=None, exclude=()):\n        """Article keys named in text, longest surface first (ties: first position)."""\n        body = norm_text(text)\n        hits = []\n        for n in self.lengths:\n            i = 0\n            while i + n <= len(body):\n                s = body[i:i + n]\n                if "\\0" not in s and s in self.surfaces:\n                    hits.append((n, i, s))\n                    body = body[:i] + "\\0" * n + body[i + n:]\n                    i += n\n                else:\n                    i += 1\n        out = []\n        for _, _, s in sorted(hits, key=lambda h: (-h[0], h[1])):\n            for key in sorted(self.surfaces[s]):\n                if key not in out and key not in exclude:\n                    out.append(key)\n        return out[:limit] if limit is not None else out\n\n    def resolve(self, text, limit=1):\n        """Article keys for a short name (an LLM answer): the exact surface, else names inside it."""\n        s = title_surface(text)\n        if s in self.surfaces:\n            return sorted(self.surfaces[s])[:limit]\n        return self.find(text, limit=limit)\n\n\n# ---------------------------------------------------------------- the LLM bridge\n\ndef bridge_prompt(question, contexts, max_chars=400):\n    """Fixed instruction + retrieved chunks + question only (no examples: public Q&A #43)."""\n    docs = "\\n\\n".join("%s\\n%s" % (c["title"], c["text"][:max_chars]) for c in contexts)\n    return ("次の資料と質問を読んでください。質問に答えるために、次に調べるべき Wikipedia の記事の名前を1つだけ書いてください。"\n            "質問の答えそのものではなく、答えを探すために調べる人物・作品・場所・組織・出来事などの名前を書きます。"\n            "記事の名前だけを出力してください。\\n\\n資料:\\n" + docs + "\\n\\n質問: " + question)\n\n\ndef parse_bridge(raw, max_chars=40):\n    """The name in an LLM output: the JSON \'answer\' if it is JSON, else the first line without quotes."""\n    text = (raw or "").strip()\n    try:\n        payload = json.loads(text)\n        if isinstance(payload, dict) and isinstance(payload.get("answer"), str):\n            text = payload["answer"]\n    except (json.JSONDecodeError, TypeError):\n        pass\n    line = next((l for l in text.splitlines() if l.strip()), "")\n    line = unicodedata.normalize("NFKC", line).strip().strip(_QUOTES).strip()\n    line = re.sub(r"^(記事名|記事|答え|回答)\\s*[:：]\\s*", "", line).strip().strip(_QUOTES).strip()\n    return line[:max_chars]\n\n\n# ---------------------------------------------------------------- policies\n\ndef check_policy(policy):\n    p = {**POLICY_DEFAULT, **(policy or {})}\n    unknown = set(p) - set(POLICY_DEFAULT)\n    if unknown:\n        raise ValueError("unknown policy keys: %s" % sorted(unknown))\n    for key, value in p.items():\n        if type(value) is not int or value < (1 if key in ("k", "link_from", "per_article") else 0):\n            raise ValueError("policy %s must be a non-negative int (k, link_from, per_article >= 1)" % key)\n    if p["first"] > p["k"]:\n        raise ValueError("policy first must be <= k")\n    return p\n\n\ndef policy_tag(policy):\n    p = check_policy(policy)\n    tag = "k%d-f%d" % (p["k"], p["first"])\n    for key, short in (("qtitle", "q"), ("link", "l"), ("answer", "a"), ("llm", "m"), ("oracle", "o")):\n        if p[key]:\n            tag += "-%s%d" % (short, p[key])\n    if p["link"] and p["link_from"] != 2:\n        tag += "f%d" % p["link_from"]\n    if p["per_article"] != 1:\n        tag += "-p%d" % p["per_article"]\n    return tag\n\n\ndef needed_articles(policy, keys_by_kind):\n    """Article keys to expand for a policy, in priority order (kind order of BRIDGE_KEYS)."""\n    p = check_policy(policy)\n    out = []\n    for kind in BRIDGE_KEYS:\n        for key in keys_by_kind.get(kind, [])[:p[kind]]:\n            if key not in out:\n                out.append(key)\n    return out\n\n\ndef assemble(first, expanded, policy, keys_by_kind):\n    """Pick the contexts.\n\n    first:    first-stage chunks in rerank order, dicts with chunk_id, title, text, score.\n    expanded: {article_key: chunks of that article with score, any order}.\n    Order of picking: the top `first` first-stage chunks; then, per article in priority order\n    (needed_articles), its best `per_article` chunks not chosen yet; then the next first-stage chunks\n    until k. Returned best score first (ties: chunk_id).\n    """\n    p = check_policy(policy)\n    chosen, seen = [], set()\n\n    def take(c):\n        if len(chosen) < p["k"] and c["chunk_id"] not in seen:\n            chosen.append(c)\n            seen.add(c["chunk_id"])\n\n    for c in first[:p["first"]]:\n        take(c)\n    for key in needed_articles(p, keys_by_kind):\n        ranked = sorted(expanded.get(key, []), key=lambda c: (-c["score"], c["chunk_id"]))\n        added = 0\n        for c in ranked:\n            if added >= p["per_article"] or len(chosen) >= p["k"]:\n                break\n            if c["chunk_id"] not in seen:\n                take(c)\n                added += 1\n    for c in first[p["first"]:]:\n        take(c)\n    return sorted(chosen, key=lambda c: (-c["score"], c["chunk_id"]))\n\n\nSWEEP_POLICIES = [\n    {"k": 5, "first": 5},\n    {"k": 8, "first": 8},\n    {"k": 8, "first": 5, "qtitle": 3},\n    {"k": 8, "first": 4, "qtitle": 2, "link": 2},\n    {"k": 8, "first": 4, "qtitle": 2, "link": 4, "link_from": 3},\n    {"k": 8, "first": 4, "qtitle": 2, "answer": 2},\n    {"k": 8, "first": 4, "qtitle": 2, "llm": 2},\n    {"k": 8, "first": 4, "qtitle": 2, "answer": 1, "llm": 1},\n    {"k": 10, "first": 4, "qtitle": 2, "link": 2, "answer": 1, "llm": 1},\n    {"k": 10, "first": 4, "qtitle": 2, "link": 2, "answer": 1, "llm": 1, "per_article": 2},\n    {"k": 8, "first": 4, "oracle": 3},\n    {"k": 10, "first": 4, "oracle": 3, "per_article": 2},\n]\nGEN_POLICIES = [\n    {"k": 8, "first": 8},\n    {"k": 8, "first": 5, "qtitle": 3},\n    {"k": 8, "first": 4, "qtitle": 2, "link": 2},\n    {"k": 8, "first": 4, "qtitle": 2, "answer": 1, "llm": 1},\n    {"k": 10, "first": 4, "qtitle": 2, "link": 2, "answer": 1, "llm": 1},\n    {"k": 8, "first": 4, "oracle": 3},\n]\n', "tools/bridge_retrieval.py", "exec"), _BR)
bridge = types.SimpleNamespace(**_BR)
_BL = {"__name__": "bridge_link"}
exec(compile('"""Finding the second article of a chained question by following title links, then re-scoring (retrieval side only).\n\nv12 showed that the paragraph picked inside a reached article is mostly right (the fact chunk ranks first\nfor 80% of the measurable derivations); what fails for compositional questions is reaching the second\narticle at all (all articles present for 0.57 of them). The v11 keys rarely name it: the LLM\'s next\narticle is the gold one for 0.11 of the compositional questions, the first answer for 0.08.\n\nThe second article is usually named in the chunk of the first article that states the first relation\n(e.g. "the director of film A is B"). Here the candidates are the article titles found in\n  * the best chunk (original-question rerank) of each question-title article, and\n  * the top first-stage chunks,\nand each candidate article is ranked by the best reranker score of its first chunks for the original\nquestion ("follow the links, then re-score"). The old "link" key took the candidates in surface-length\norder without re-scoring.\n\nPure Python, prints no text. Chunk text is never edited; only article choice changes.\n"""\n\nLINK_CAND_MAX = 12      # candidate articles per question\nLINK_PER_SOURCE = 8     # titles taken from one source chunk\nRANK_CAP = 20           # first chunks of a candidate article scored to rank it\nFIRST_SOURCES = 3       # top first-stage chunks used as link sources\n\nVARIANTS = (\n    {"name": "cur", "policy": {"k": 8, "first": 4, "qtitle": 2, "answer": 1, "llm": 1}, "link": "none"},   # v11 official\n    {"name": "oldlink_l2", "policy": {"k": 8, "first": 4, "qtitle": 2, "link": 2}, "link": "old"},\n    {"name": "relink_l2", "policy": {"k": 8, "first": 4, "qtitle": 2, "link": 2}, "link": "relink"},\n    {"name": "relink_l1a1", "policy": {"k": 8, "first": 4, "qtitle": 2, "link": 1, "answer": 1}, "link": "relink"},\n    {"name": "relink_l1m1", "policy": {"k": 8, "first": 4, "qtitle": 2, "link": 1, "llm": 1}, "link": "relink"},\n    {"name": "relink_f3l1a1m1", "policy": {"k": 8, "first": 3, "qtitle": 2, "link": 1, "answer": 1, "llm": 1},\n     "link": "relink"},\n)\n\n\ndef link_candidates(sources, matcher, key_of, exclude=(), limit=LINK_CAND_MAX, per_source=LINK_PER_SOURCE):\n    """Article keys named in the source chunks, in source order (a chunk never links to its own article)."""\n    out, skip = [], set(exclude)\n    for c in sources:\n        for key in matcher.find(c["text"], limit=per_source, exclude=skip | {key_of(c["title"])}):\n            if key not in out:\n                out.append(key)\n                if len(out) >= limit:\n                    return out\n    return out\n\n\ndef rank_candidates(cands, best_scores):\n    """Candidates by their best chunk score (higher first); ties keep the discovery order."""\n    pos = {c: i for i, c in enumerate(cands)}\n    return sorted(cands, key=lambda c: (-best_scores.get(c, float("-inf")), pos[c]))\n\n\ndef link_keys(keys, policy_link, relink):\n    """keys_by_kind for bridge.assemble with the link slot taken from the chosen source."""\n    out = dict(keys)\n    out["link"] = {"none": [], "old": keys.get("link", []), "relink": relink}[policy_link]\n    return out\n\n\ndef best_rank(order, gold):\n    """1-based best rank of any gold key in order; None if absent."""\n    found = [i + 1 for i, k in enumerate(order) if k in gold]\n    return min(found) if found else None\n\n\ndef bucket(rank):\n    if rank is None:\n        return "none"\n    if rank <= 2:\n        return str(rank)\n    return "3-5" if rank <= 5 else ">5"\n\n\ndef summarize_links(rows):\n    """rows: per question {\'type\',\'extra_gold\',\'n_cands\',\'in_cands\',\'relink\',\'oldlink\',\'answer\',\'llm\'}.\n\n    extra_gold: the question has a gold article that is not a question-title article (the one to reach).\n    relink / oldlink: best rank of such an article in the ordering; answer / llm: the key names one.\n    """\n    out = {}\n    groups = {"all": rows}\n    for r in rows:\n        groups.setdefault(r["type"], []).append(r)\n    for name, group in sorted(groups.items()):\n        need = [r for r in group if r["extra_gold"]]\n        s = {"n": len(group), "need_second": len(need),\n             "cands_mean": round(sum(r["n_cands"] for r in group) / len(group), 2) if group else None,\n             "in_cands": sum(r["in_cands"] for r in need), "answer_names_it": sum(r["answer"] for r in need),\n             "llm_names_it": sum(r["llm"] for r in need)}\n        for kind in ("relink", "oldlink"):\n            counts = {"1": 0, "2": 0, "3-5": 0, ">5": 0, "none": 0}\n            for r in need:\n                counts[bucket(r[kind])] += 1\n            s["rank_" + kind] = counts\n        out[name] = s\n    return out\n', "tools/bridge_link.py", "exec"), _BL)
blink = types.SimpleNamespace(**_BL)
_PA = {"__name__": "para_select"}
exec(compile('"""Which paragraph of an expanded article to give the reader (retrieval side only).\n\nThe v11 bridge retrieval reaches the right articles (hop_v1: 0.85, 1.0 with the gold articles), but\nthe paragraph holding the needed fact is in the 8 contexts for only about half of the questions, even\nwith the gold articles. Each expanded article contributes its best chunk among its first 40, scored\nby the reranker with the original question. For a compositional question the text is mostly about the\nfirst entity, so inside the second article the fact paragraph may not win.\n\nVariants compared here (all keep the chunk text as is; LLM output is only a search query):\n  orig   reranker(original question)                       -- the v11 official selection\n  title  reranker(article title + " " + question)\n  sub    reranker(sub-query): the LLM writes what to look up in that article (query decomposition,\n         public Q&A rows 12/15/26/40; fixed instruction, no examples: rows 35/44)\n  rrf    reciprocal-rank fusion of orig and sub inside the article\n  cap    40 (current) or 200 first chunks of the article\n\nThe chosen chunk keeps its original-question score for the final ordering of the 8 contexts, so the\norder rule is the one v11 was trained with. Pure Python, prints no text.\n"""\nimport re\nimport unicodedata\n\nMAX_CAP = 200\nRRF_K = 60\nQUERY_KINDS = ("orig", "title", "sub")\nSELECTIONS = ("orig", "title", "sub", "rrf")\nVARIANTS = (\n    {"name": "orig_c40", "query": "orig", "cap": 40},     # v11 official\n    {"name": "orig_c200", "query": "orig", "cap": 200},\n    {"name": "title_c40", "query": "title", "cap": 40},\n    {"name": "sub_c40", "query": "sub", "cap": 40},\n    {"name": "rrf_c40", "query": "rrf", "cap": 40},\n    {"name": "sub_c200", "query": "sub", "cap": 200},\n    {"name": "rrf_c200", "query": "rrf", "cap": 200},\n)\n_QUOTES = "「」『』\\"\'“”‘’()（）[]【】"\n_PREFIX = re.compile(r"^(検索文|検索クエリ|クエリ|答え|回答)\\s*[:：]\\s*")\n\n\ndef subquery_prompt(question, title):\n    """Fixed instruction + article title + question (no examples)."""\n    return ("次の質問に答えるために、Wikipedia の記事「%s」の中から必要な段落を探します。"\n            "この記事で調べるべきことを、短い検索文で1つだけ書いてください。検索文だけを出力してください。"\n            "\\n\\n質問: %s" % (title, question))\n\n\ndef parse_subquery(raw, fallback, max_chars=80):\n    """First non-empty line without quotes or a label; the fallback (the question) if nothing is left."""\n    line = next((l for l in (raw or "").splitlines() if l.strip()), "")\n    line = unicodedata.normalize("NFKC", line).strip().strip(_QUOTES).strip()\n    line = _PREFIX.sub("", line).strip().strip(_QUOTES).strip()\n    return line[:max_chars] if line else fallback\n\n\ndef title_query(title, question):\n    return "%s %s" % (title, question)\n\n\ndef ranks(scores):\n    """1-based rank of each position (higher score first, ties by position)."""\n    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))\n    out = [0] * len(scores)\n    for r, i in enumerate(order, 1):\n        out[i] = r\n    return out\n\n\ndef selection_scores(scores, kind, k=RRF_K):\n    """Selection score per chunk for a selection kind; scores: {query kind: [score per chunk]}."""\n    if kind in QUERY_KINDS:\n        return list(scores[kind])\n    if kind == "rrf":\n        a, b = ranks(scores["orig"]), ranks(scores["sub"])\n        return [1.0 / (k + x) + 1.0 / (k + y) for x, y in zip(a, b)]\n    raise ValueError("unknown selection kind: %r" % kind)\n\n\ndef selection(chunks, scores, kind, cap=None):\n    """Expanded chunks for assemble_sel: score = original-question score (ordering), sel = selection score."""\n    n = len(chunks) if cap is None else min(cap, len(chunks))\n    head = {name: values[:n] for name, values in scores.items()}\n    sel = selection_scores(head, kind)\n    return [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"], "score": head["orig"][i], "sel": sel[i]}\n            for i, c in enumerate(chunks[:n])]\n\n\ndef assemble_sel(bridge, first, expanded, policy, keys_by_kind):\n    """bridge.assemble, except that each article\'s chunks are picked by \'sel\' (default: \'score\').\n\n    The returned contexts are ordered by \'score\' (the original-question reranker score), as in v11.\n    """\n    p = bridge.check_policy(policy)\n    chosen, seen = [], set()\n\n    def take(c):\n        if len(chosen) < p["k"] and c["chunk_id"] not in seen:\n            chosen.append(c)\n            seen.add(c["chunk_id"])\n\n    for c in first[:p["first"]]:\n        take(c)\n    for key in bridge.needed_articles(p, keys_by_kind):\n        ranked = sorted(expanded.get(key, []), key=lambda c: (-c.get("sel", c["score"]), c["chunk_id"]))\n        added = 0\n        for c in ranked:\n            if added >= p["per_article"] or len(chosen) >= p["k"]:\n                break\n            if c["chunk_id"] not in seen:\n                take(c)\n                added += 1\n    for c in first[p["first"]:]:\n        take(c)\n    return sorted(chosen, key=lambda c: (-c["score"], c["chunk_id"]))\n\n\n# ---------------------------------------------------------------- diagnosis (hop_v1, evaluation only)\n\ndef support_positions(objects, texts):\n    """Positions (in article order) of the chunk texts holding any of the objects; both normalized."""\n    objects = [o for o in objects if o]\n    return [i for i, t in enumerate(texts) if any(o in t for o in objects)]\n\n\ndef best_rank(sel, positions):\n    """Best 1-based rank among the support positions scored (inside len(sel)); None if none was scored."""\n    scored = [p for p in positions if p < len(sel)]\n    if not scored:\n        return None\n    r = ranks(sel)\n    return min(r[p] for p in scored)\n\n\ndef bucket(rank):\n    if rank is None:\n        return "none"\n    if rank == 1:\n        return "1"\n    if rank <= 3:\n        return "2-3"\n    if rank <= 10:\n        return "4-10"\n    return ">10"\n\n\ndef summarize_diag(rows):\n    """rows: per derivation {\'type\',\'hop\',\'resolved\',\'n_chunks\',\'support_any\',\'support_in40\',\'support_in200\',\'rank\'}."""\n    out = {}\n    groups = {}\n    for r in rows:\n        for name in ("all", "%s_hop%d" % (r["type"], r["hop"] + 1)):\n            groups.setdefault(name, []).append(r)\n    for name, group in sorted(groups.items()):\n        ok = [r for r in group if r["resolved"]]\n        s = {"n": len(group), "resolved": len(ok), "support_any": sum(r["support_any"] for r in ok),\n             "support_in40": sum(r["support_in40"] for r in ok), "support_in200": sum(r["support_in200"] for r in ok),\n             "chunks_gt40": sum(r["n_chunks"] > 40 for r in ok), "chunks_gt200": sum(r["n_chunks"] > 200 for r in ok)}\n        for kind in SELECTIONS:\n            counts = {"1": 0, "2-3": 0, "4-10": 0, ">10": 0, "none": 0}\n            for r in ok:\n                counts[bucket(r["rank"][kind])] += 1\n            s["rank_" + kind] = counts\n        out[name] = s\n    return out\n', "tools/para_select.py", "exec"), _PA)
para = types.SimpleNamespace(**_PA)
_V11 = {"__name__": "v11_teacher", "article_key": article_key}
exec(compile('"""v11 teachers: the reader learns to answer from the contexts of the bridge retrieval (k = 8).\n\nhop_v1 / covered319 showed that the bridge retrieval gathers the articles (articles_all 0.66 -> 0.87)\nbut v9 does not answer more questions, even with the gold articles: the reader is the bottleneck.\nv11 trains the reader on the same kind of input it gets at inference:\n\n  questions  pool_v1 (auto-wiki-qa single, rule-composed hop2, JEMHopQA train without yes/no)\n             + the v9 JSQuAD teacher questions (run 2611151120), all re-retrieved\n  contexts   the inference retrieval (4 retrievers, RRF, rerank) + the bridge expansion\n             (tools/bridge_retrieval.py, policy TEACHER_POLICY), contexts of the proxy-eval\n             articles removed (and, for train rows, of the dev articles)\n  gold       every evidence hop must have a chunk in the contexts; a missing one is put in place of\n             the lowest-scoring non-gold context (RAFT-style). Whether it was there naturally is kept.\n  target     {"answer": reference answer, "chunk_id": the best-scoring gold chunk containing it}\n\nMechanical rules only (rule 6.2): nothing is chosen by reading the text. Pure Python, prints nothing.\n"""\nimport hashlib\nimport json\nimport unicodedata\nfrom collections import Counter\nfrom pathlib import Path\n\ntry:   # local tests; in Colab article_key is a global (tools/context_selection.py is exec\'d first)\n    from tools.context_selection import article_key\nexcept ImportError:\n    pass\n\nV11_POLICY = "v11_bridge_k8_gold_v1"\nTEACHER_POLICY = {"k": 8, "first": 4, "qtitle": 2, "answer": 1, "llm": 1}\nYES_NO_ANSWERS = {"yes", "no", "はい", "いいえ"}\nSOURCES = ("hop2", "single", "jemhop", "jsquad")\nSAMPLE_SIZES = {"hop2_train": 1000, "single_train": 700, "jemhop_train": None, "jsquad_train": None,\n                "hop2_dev": None, "single_dev": 100, "jsquad_dev": None}\n\n\ndef norm(text):\n    return "".join(unicodedata.normalize("NFKC", text or "").casefold().split())\n\n\ndef stable_hash(text):\n    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)\n\n\ndef sha256_text(text):\n    return hashlib.sha256(text.encode("utf-8")).hexdigest()\n\n\n# ---------------------------------------------------------------- questions\n\ndef _q(q_id, source, split, question, answer, title, gold_keys, gold_groups):\n    return {"q_id": q_id, "source": source, "split": split, "question": question, "answers": [answer],\n            "title": title, "gold_keys": list(gold_keys), "gold_groups": [[int(c) for c in g] for g in gold_groups]}\n\n\ndef pool_questions(pool, jsquad):\n    """All candidate questions, unsampled. Returns (questions, skip reasons).\n\n    pool:   {"single_train", "single_dev", "hop2_train", "hop2_dev", "jemhop_train"} -> rows of pool_v1\n    jsquad: {"train", "dev"} -> rows of the v9 retrieval teacher\n    """\n    out, skips = [], Counter()\n    for split in ("train", "dev"):\n        for r in pool.get("single_" + split, []):\n            out.append(_q("single:" + r["id"], "single", split, r["question"], r["answer"], r["title"],\n                          [r["key"]], [r["chunks"]]))\n        for r in pool.get("hop2_" + split, []):\n            out.append(_q("hop2:" + r["id"], "hop2", split, r["question"], r["answer"], r["bridge"],\n                          [r["first_key"], r["key"]], [h["chunks"] for h in r["hops"]]))\n        for r in jsquad.get(split, []):\n            out.append(_q("jsquad:" + r["q_id"], "jsquad", split, r["question"], r["target"]["answer"], r["title"],\n                          [article_key(r["title"])], [[r["target"]["chunk_id"]]]))\n    for r in pool.get("jemhop_train", []):\n        if norm(r["answer"]) in YES_NO_ANSWERS:\n            skips["jemhop_yes_no"] += 1     # the official yes/no answer format is unknown (as in v8)\n            continue\n        out.append(_q("jemhop:" + r["id"], "jemhop", "train", r["question"], r["answer"], r["keys"][-1],\n                      r["keys"], [h["chunks"] for h in r["hops"]]))\n    return out, dict(skips)\n\n\ndef sample_questions(questions, sizes, reserved):\n    """Deterministic sample (sha256 of q_id). Returns (sampled, skip reasons).\n\n    reserved: article keys of the proxy evals; questions touching them are dropped. Train questions\n    touching a dev question\'s article are dropped too. single: one question per article.\n    """\n    skips = Counter()\n    seen_q = set()\n    kept = []\n    for q in sorted(questions, key=lambda q: (q["split"] != "dev", stable_hash(q["q_id"]))):   # dev first\n        nq = norm(q["question"])\n        if set(q["gold_keys"]) & reserved:\n            skips["eval_article"] += 1\n        elif not q["question"].strip() or not norm(q["answers"][0]) or not all(q["gold_groups"]):\n            skips["empty"] += 1\n        elif nq in seen_q:\n            skips["duplicate_question"] += 1\n        else:\n            seen_q.add(nq)\n            kept.append(q)\n    dev_keys = {k for q in kept if q["split"] == "dev" for k in q["gold_keys"]}\n    out, per_article = [], set()\n    groups = {}\n    for q in kept:\n        if q["split"] == "train" and set(q["gold_keys"]) & dev_keys:\n            skips["dev_article"] += 1\n            continue\n        groups.setdefault("%s_%s" % (q["source"], q["split"]), []).append(q)\n    for name in sorted(groups):\n        limit = sizes.get(name)\n        taken = 0\n        for q in groups[name]:          # already in sha256 order\n            if limit is not None and taken >= limit:\n                break\n            if q["source"] == "single":\n                key = (q["split"], q["gold_keys"][0])\n                if key in per_article:\n                    continue\n                per_article.add(key)\n            out.append(q)\n            taken += 1\n        skips["not_sampled_" + name] = len(groups[name]) - taken\n    return out, {k: v for k, v in skips.items() if v}\n\n\n# ---------------------------------------------------------------- contexts\n\ndef teacher_contexts(q, first, expanded, keys, policy, blocked, gold_scored, assemble):\n    """Contexts of one teacher row.\n\n    first:       first-stage chunks with "score", rerank order\n    expanded:    {article key: chunks with "score"}\n    keys:        article keys by kind for bridge_retrieval.assemble\n    blocked:     article keys never shown (proxy evals; dev articles for train rows)\n    gold_scored: one list per gold group, the group\'s chunks with "score"\n    Returns (contexts best-first, natural: [group present before insertion], inserted count).\n    """\n    first = [c for c in first if article_key(c["title"]) not in blocked]\n    expanded = {k: v for k, v in expanded.items() if k not in blocked}\n    ctx = assemble(first, expanded, policy, keys)\n    k = policy["k"]\n    gold_ids = {c["chunk_id"] for g in gold_scored for c in g}\n    have = {c["chunk_id"] for c in ctx}\n    natural = [any(c["chunk_id"] in have for c in g) for g in gold_scored]\n    inserted = 0\n    for g, present in zip(gold_scored, natural):\n        if present:\n            continue\n        best = sorted(g, key=lambda c: (-c["score"], c["chunk_id"]))[0]\n        if len(ctx) >= k:\n            victims = [c for c in ctx if c["chunk_id"] not in gold_ids]\n            if not victims:\n                raise ValueError("no room for the gold chunk: " + q["q_id"])\n            victim = min(victims, key=lambda c: (c["score"], -c["chunk_id"]))\n            ctx = [c for c in ctx if c["chunk_id"] != victim["chunk_id"]]\n        ctx.append(best)\n        inserted += 1\n    ctx = sorted(ctx, key=lambda c: (-c["score"], c["chunk_id"]))\n    return ctx, natural, inserted\n\n\ndef pick_target(q, ctx):\n    """(target chunk, answer_in_target). The best-scoring gold chunk that contains the answer; else\n    the gold chunk of the hop whose article is named by the answer (comparison questions), else the\n    last hop\'s best gold chunk. ctx is best-first."""\n    answer = norm(q["answers"][0])\n    gold = {c for g in q["gold_groups"] for c in g}\n    hits = [c for c in ctx if c["chunk_id"] in gold and answer in norm(c["text"])]\n    if hits:\n        return hits[0], True\n    try:\n        group = q["gold_groups"][q["gold_keys"].index(article_key(q["answers"][0]))]\n    except ValueError:\n        group = q["gold_groups"][-1]\n    return next(c for c in ctx if c["chunk_id"] in set(group)), False\n\n\ndef teacher_row(q, ctx, natural, inserted, policy_tag):\n    target, in_target = pick_target(q, ctx)\n    rank = next(i for i, c in enumerate(ctx) if c["chunk_id"] == target["chunk_id"])\n    return {"q_id": q["q_id"], "source": q["source"], "split": q["split"], "title": q["title"],\n            "question": q["question"], "gold_keys": q["gold_keys"],\n            "contexts": [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]} for c in ctx],\n            "context_keys": [article_key(c["title"]) for c in ctx],\n            "target": {"answer": q["answers"][0], "chunk_id": target["chunk_id"]},\n            "provenance": {"alignment": V11_POLICY, "policy": policy_tag, "target_rank": rank, "human_reviewed": False,\n                           "evidence_quote": target["text"], "chunk_text_sha256": sha256_text(target["text"]),\n                           "answer_in_target": in_target, "natural_gold": natural, "gold_inserted": inserted}}\n\n\ndef interleave(rows):\n    """Round-robin over the sources (in SOURCES order) so that the first dev rows cover every source."""\n    by = {s: [r for r in rows if r["source"] == s] for s in SOURCES}\n    out = []\n    while any(by.values()):\n        for s in SOURCES:\n            if by[s]:\n                out.append(by[s].pop(0))\n    return out\n\n\ndef teacher_stats(rows):\n    out = {}\n    for split in ("train", "dev"):\n        for source in SOURCES + ("all",):\n            g = [r for r in rows if r["split"] == split and (source == "all" or r["source"] == source)]\n            if not g:\n                continue\n            p = [r["provenance"] for r in g]\n            out["%s_%s" % (split, source)] = {\n                "n": len(g),\n                "all_gold_natural": round(sum(all(x["natural_gold"]) for x in p) / len(g), 4),\n                "answer_hop_natural": round(sum(x["natural_gold"][-1] for x in p) / len(g), 4),\n                "rows_with_insertion": sum(x["gold_inserted"] > 0 for x in p),\n                "answer_in_target": round(sum(x["answer_in_target"] for x in p) / len(g), 4),\n                "target_rank": dict(sorted(Counter(x["target_rank"] for x in p).items())),\n                "distinct_articles_mean": round(sum(len(set(r["context_keys"])) for r in g) / len(g), 2),\n                "chars_mean": round(sum(sum(len(c["title"]) + len(c["text"]) for c in r["contexts"]) for r in g) / len(g))}\n    return out\n\n\n# ---------------------------------------------------------------- save / load\n\ndef save_v11_teacher(outdir, rows, cfg, extra):\n    outdir = Path(outdir)\n    outdir.mkdir(parents=True, exist_ok=False)\n    files = {}\n    data = {"train": [r for r in rows if r["split"] == "train"],\n            "dev": interleave([r for r in rows if r["split"] == "dev"])}\n    for split, split_rows in data.items():\n        path = outdir / (split + ".jsonl")\n        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\\n" for r in split_rows), encoding="utf-8")\n        files[split] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "n": len(split_rows)}\n    files["review_only"] = {"sha256": None, "n": 0}\n    summary = {"schema_version": "sft_teacher_v11_bridge", "config": cfg, "files": files,\n               "human_reviewed_examples": 0, "stats": teacher_stats(rows),\n               "source_counts": {s: dict(Counter(r["source"] for r in v)) for s, v in data.items()}, **extra,\n               "note": "Inputs: inference retrieval + bridge expansion (k=8); a missing gold chunk replaces the "\n                       "lowest-scoring non-gold context. Mechanical rules, not semantic verification."}\n    (outdir / "dataset_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")\n    return summary\n\n\ndef validate_v11_row(row, split, cfg):\n    p = row["provenance"]\n    assert row["split"] == split and row["source"] in SOURCES\n    assert p["alignment"] == cfg["alignment_policy"] == V11_POLICY and p["human_reviewed"] is False\n    ids = [c["chunk_id"] for c in row["contexts"]]\n    assert len(ids) == len(set(ids)) and 0 < len(ids) <= cfg["policy"]["k"]\n    assert len(row["context_keys"]) == len(ids)\n    for c in row["contexts"]:\n        assert set(c) == {"chunk_id", "title", "text"} and type(c["chunk_id"]) is int\n    target = row["contexts"][p["target_rank"]]\n    assert target["chunk_id"] == row["target"]["chunk_id"]\n    assert target["text"] == p["evidence_quote"] and sha256_text(target["text"]) == p["chunk_text_sha256"]\n    assert set(row["target"]) == {"answer", "chunk_id"} and isinstance(row["target"]["answer"], str) and row["target"]["answer"]\n    assert p["answer_in_target"] == (norm(row["target"]["answer"]) in norm(target["text"]))\n\n\ndef load_v11_teacher_rows(dataset_dir, cfg):\n    """Rows by split, checked: sha256, counts, every row, no train/dev overlap of questions or articles."""\n    root = Path(dataset_dir)\n    manifest = json.loads((root / "dataset_manifest.json").read_text(encoding="utf-8"))\n    if manifest["config"] != cfg:\n        raise ValueError("教師データの設定が今回の設定と一致しない")\n    data = {}\n    for split in ("train", "dev"):\n        raw = (root / (split + ".jsonl")).read_bytes()\n        if hashlib.sha256(raw).hexdigest() != manifest["files"][split]["sha256"]:\n            raise ValueError("教師データの SHA256 が一致しない: " + split)\n        data[split] = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line]\n        assert len(data[split]) == manifest["files"][split]["n"]\n        for row in data[split]:\n            validate_v11_row(row, split, cfg)\n    qids = [r["q_id"] for rows in data.values() for r in rows]\n    assert len(qids) == len(set(qids))\n    questions = {s: {norm(r["question"]) for r in rows} for s, rows in data.items()}\n    assert not questions["train"] & questions["dev"]\n    dev_keys = {k for r in data["dev"] for k in r["gold_keys"]}\n    for r in data["train"]:\n        assert not set(r["gold_keys"]) & dev_keys and not set(r["context_keys"]) & dev_keys\n    reserved = set(manifest["reserved_eval_keys"])\n    for rows in data.values():\n        for r in rows:\n            assert not (set(r["gold_keys"]) | set(r["context_keys"])) & reserved\n    return data, manifest\n', "tools/v11_teacher.py", "exec"), _V11)
v11 = types.SimpleNamespace(**_V11)

# 1) Copy ONLY chunks + chunk_offsets.npy from Drive cache (skips 8GB dense/BM25 indexes!)
_t0 = time.time()
_cache_root = os.path.join(DRIVE_ROOT, "LLM講座最終コンペ_cache", "hf_datasets",
                           HF_REPO.replace("/", "__") + "@" + HF_REVISION)
_cache_chunks = os.path.join(_cache_root, "data", "chunks")
_cache_off = os.path.join(_cache_root, "index", "chunk_offsets.npy")
os.makedirs(CHUNKS_DIR, exist_ok=True)
os.makedirs(os.path.dirname(OFFSETS_PATH), exist_ok=True)
if os.path.isdir(_cache_chunks) and os.path.isfile(_cache_off):
    if not os.path.isfile(OFFSETS_PATH):
        shutil.copy2(_cache_off, OFFSETS_PATH)
    for _fn in sorted(os.listdir(_cache_chunks)):
        if _fn.startswith("chunks-") and _fn.endswith(".jsonl"):
            _dst = os.path.join(CHUNKS_DIR, _fn)
            if not os.path.isfile(_dst):
                shutil.copy2(os.path.join(_cache_chunks, _fn), _dst)
    print("[pC1] copied chunks+offsets from Drive cache (%.0f s)" % (time.time() - _t0))
else:
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    import huggingface_hub.constants as _hfc
    _hfc.HF_HUB_DISABLE_XET = True
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=HF_REPO, repo_type="dataset", revision=HF_REVISION, local_dir=LOCAL_DATA,
                      allow_patterns=["data/chunks/chunks-*.jsonl", "index/chunk_offsets.npy"],
                      token=os.environ.get("HF_TOKEN"), max_workers=2, etag_timeout=30)
    print("[pC1] downloaded chunks+offsets from HF (%.0f s)" % (time.time() - _t0))

CHUNK_FILES = sorted(f for f in os.listdir(CHUNKS_DIR) if f.startswith("chunks-") and f.endswith(".jsonl"))
CHUNK_OFFSETS = np.load(OFFSETS_PATH)
_HANDLES = {}


def get_chunks(chunk_ids):
    out = []
    for cid in chunk_ids:
        fno, off, ln = CHUNK_OFFSETS[int(cid)]
        name = CHUNK_FILES[int(fno)]
        if name not in _HANDLES:
            _HANDLES[name] = open(os.path.join(CHUNKS_DIR, name), "rb")
        fh = _HANDLES[name]
        fh.seek(int(off))
        out.append(json.loads(fh.read(int(ln))))
    return out


# 2) Rebuild exact deterministic TARGET_QUESTIONS from pool_v2 & attach saved 1st-stage reranked_ids
def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _h(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


SFT_LIMITS = {"hop2_train": 1850, "comp2_train": 340, "jemhop_train": None, "single_train": 1000,
              "hop2_dev": 120, "comp2_dev": 57, "jemhop_dev": None, "single_dev": 100}
DPO_LIMITS = {"hop2": 525, "comp2": 96, "single": 600}
_ORIGIN_PRIO = {"niilc": 0, "jsquad_train": 1, "jsquad_valid": 1, "jaquad": 2, "awqa": 3}


def _to_q(src, split, r):
    if src == "single":
        gkeys, ggroups = [r["key"]], [r["chunks"]]
    elif src == "hop2":
        gkeys, ggroups = [r["first_key"], r["key"]], [h["chunks"] for h in r["hops"]]
    else:
        gkeys, ggroups = list(r["keys"]), [h["chunks"] for h in r["hops"]]
    return {
        "q_id": "%s:%s" % (src, r["id"]), "source": src, "split": split,
        "question": r["question"], "answers": [r["answer"]],
        "title": r.get("title") or r.get("bridge") or gkeys[-1],
        "gold_keys": gkeys, "gold_groups": ggroups,
    }


TARGET_QUESTIONS, _used_ids = [], set()
for _split in ("train", "dev"):
    for _src in ("hop2", "comp2", "jemhop", "single"):
        _raw = _read_jsonl(os.path.join(POOL_V2_DIR, "%s_%s.jsonl" % (_src, _split)))
        if _src == "single":
            _raw.sort(key=lambda r: (_ORIGIN_PRIO.get(r.get("origin", "awqa"), 9), _h(str(r["id"]))))
        else:
            _raw.sort(key=lambda r: _h(str(r["id"])))
        _lim = SFT_LIMITS["%s_%s" % (_src, _split)]
        _taken, _art_cnt = 0, Counter()
        for _r in _raw:
            if _src == "jemhop" and v11.norm(_r["answer"]) in v11.YES_NO_ANSWERS:
                continue
            if _lim is not None and _taken >= _lim:
                break
            if _src == "single" and _art_cnt[_r["key"]] >= 2:
                continue
            _q = _to_q(_src, _split, _r)
            if not _q["gold_keys"] or not all(_q["gold_groups"]):
                continue
            TARGET_QUESTIONS.append(_q)
            _used_ids.add(_q["q_id"])
            _art_cnt[_r.get("key", "")] += 1
            _taken += 1

for _src, _lim in DPO_LIMITS.items():
    _raw = _read_jsonl(os.path.join(POOL_V2_DIR, "%s_train.jsonl" % _src))
    _raw.sort(key=lambda r: _h("dpo:" + str(r["id"])))
    _taken = 0
    for _r in _raw:
        if _taken >= _lim:
            break
        _qid = "%s:%s" % (_src, _r["id"])
        if _qid in _used_ids:
            continue
        _q = _to_q(_src, "dpo_pool", _r)
        if not _q["gold_keys"] or not all(_q["gold_groups"]):
            continue
        TARGET_QUESTIONS.append(_q)
        _used_ids.add(_qid)
        _taken += 1

_saved_rows = json.loads(Path(SAVED_FS_PATH).read_text(encoding="utf-8"))
RERANKED_IDS = {r["q_id"]: r["reranked_ids"] for r in _saved_rows}
_missing_fs = sum(1 for q in TARGET_QUESTIONS if q["q_id"] not in RERANKED_IDS)
if _missing_fs:
    raise RuntimeError("保存済み1段目に不足 q_id がある: %d" % _missing_fs)
print("[pC1] reused saved 1st-stage reranked_ids for all %d questions!" % len(TARGET_QUESTIONS))

# 3) Load base Ruri reranker (exact v19 settings: batch_size=8, max_length=512, no section_heading)
RERANKER_MODEL = "cl-nagoya/ruri-v3-reranker-310m"
RERANKER_REV = "2c23c61a90583f0348880a2ffb2d7fd29e2d14f1"
RERANKER_BATCH = 8


class FastReranker:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.fp32 = self.device == "cpu"
        dtype = torch.float32 if self.fp32 else torch.float16
        self.tok = AutoTokenizer.from_pretrained(RERANKER_MODEL, revision=RERANKER_REV)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            RERANKER_MODEL, revision=RERANKER_REV, dtype=dtype
        ).to(self.device).eval()

    @torch.inference_mode()
    def score(self, query, passages):
        scores = []
        for i in range(0, len(passages), RERANKER_BATCH):
            batch = passages[i:i + RERANKER_BATCH]
            enc = self.tok([query] * len(batch), batch, padding=True, truncation=True,
                           max_length=512, return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits.float()
            if not torch.isfinite(logits).all() and not self.fp32:
                self.model.float()
                self.fp32 = True
                logits = self.model(**enc).logits.float()
            col = logits[:, 0] if logits.shape[-1] == 1 else logits[:, -1]
            scores.extend(col.cpu().tolist())
        return scores


reranker = FastReranker()
EVAL_ROOT = DRIVE_ROOT + "/LLM講座最終コンペ_validation/eval_sets"
with open(os.path.join(EVAL_ROOT, "article_index_%s.json" % HF_REVISION[:12]), encoding="utf-8") as _f:
    ARTICLE_INDEX = json.load(_f)
MATCHER = bridge.TitleMatcher(ARTICLE_INDEX["titles"])

CONTEXT_TOP_K = 20
BRIDGE_POLICY = {"k": 8, "first": 4, "qtitle": 2, "link": 2}
ARTICLE_CAP = 40
DEV_KEYS = {k for q in TARGET_QUESTIONS if q["split"] == "dev" for k in q["gold_keys"]}
_SCORES = {}


def scored(q, chunks):
    need = [c for c in chunks if (q["q_id"], c["chunk_id"]) not in _SCORES]
    if need:
        for c, s in zip(need, reranker.score(q["question"], [c["title"] + "\n" + c["text"] for c in need])):
            _SCORES[(q["q_id"], c["chunk_id"])] = float(s)
    return [{"chunk_id": c["chunk_id"], "title": c["title"], "section_heading": c.get("section_heading"),
             "text": c["text"], "score": _SCORES[(q["q_id"], c["chunk_id"])]} for c in chunks]


def expand(q, key):
    return scored(q, get_chunks(ARTICLE_INDEX["chunks"][key][:ARTICLE_CAP]))


# 4) Load any existing checkpoint so disconnects never lose work!
os.makedirs(PC1_OUT_DIR, exist_ok=True)
OUT_ROWS = {"train": [], "dev": [], "dpo_pool": []}
DONE_QIDS = set()
SKIPS = Counter()
if os.path.isfile(CKPT_PATH):
    with open(CKPT_PATH, encoding="utf-8") as _f:
        for _ln in _f:
            if not _ln.strip():
                continue
            _rec = json.loads(_ln)
            DONE_QIDS.add(_rec["q_id"])
            if _rec.get("_skip"):
                SKIPS[_rec["_skip"]] += 1
            else:
                OUT_ROWS[_rec["split"]].append(_rec)
    print("[pC1] resumed from checkpoint: %d / %d already done" % (len(DONE_QIDS), len(TARGET_QUESTIONS)))

_t = time.time()
_pending_buf = []
_built_this_run = 0


def _flush_ckpt():
    if not _pending_buf:
        return
    with open(CKPT_PATH, "a", encoding="utf-8") as _cf:
        for _r in _pending_buf:
            _cf.write(json.dumps(_r, ensure_ascii=False) + "\n")
        _cf.flush()
        os.fsync(_cf.fileno())
    _pending_buf.clear()


for idx, q in enumerate(TARGET_QUESTIONS):
    _qid = q["q_id"]
    if _qid in DONE_QIDS:
        continue
    _fs_ids = (RERANKED_IDS.get(_qid) or [])[:CONTEXT_TOP_K]
    _first = scored(q, get_chunks(_fs_ids)) if _fs_ids else []
    _qtitle = MATCHER.find(q["question"], limit=5)
    _qkeys = _qtitle[:2]
    _sources = [max(expand(q, key), key=lambda c: (c["score"], -c["chunk_id"])) for key in _qkeys
                if ARTICLE_INDEX["chunks"].get(key)]
    _sources += _first[:blink.FIRST_SOURCES]
    _cands = blink.link_candidates(_sources, MATCHER, article_key, exclude=set(_qkeys))
    _best = {}
    for _c in _cands:
        _sc = scored(q, get_chunks(ARTICLE_INDEX["chunks"][_c][:blink.RANK_CAP]))
        _best[_c] = max(x["score"] for x in _sc) if _sc else float("-inf")
    _keys = {"qtitle": _qtitle, "link": blink.rank_candidates(_cands, _best), "answer": [], "llm": [], "oracle": []}
    _blocked = DEV_KEYS if q["split"] != "dev" else set()
    _keys = {k: [x for x in v if x not in _blocked] for k, v in _keys.items()}

    _expanded = {}
    for key in bridge.needed_articles(BRIDGE_POLICY, _keys):
        _ch = expand(q, key)
        _ps = {"orig": [c["score"] for c in _ch],
               "title": reranker.score(para.title_query(title_surface(ARTICLE_INDEX["titles"][key]), q["question"]),
                                       [c["title"] + "\n" + c["text"] for c in _ch]) if _ch else []}
        _expanded[key] = para.selection(_ch, _ps, "title")

    _gold = [scored(q, get_chunks(g)) for g in q["gold_groups"]]
    try:
        _ctx, _natural, _inserted = v11.teacher_contexts(
            q, _first, _expanded, _keys, BRIDGE_POLICY, _blocked, _gold,
            lambda f, e, p, k: para.assemble_sel(bridge, f, e, p, k),
        )
    except ValueError:
        SKIPS["no_room_for_gold"] += 1
        _pending_buf.append({"q_id": _qid, "_skip": "no_room_for_gold"})
        _SCORES.clear()
        _built_this_run += 1
        if len(_pending_buf) >= 100:
            _flush_ckpt()
        continue

    _target, _in_target = v11.pick_target(q, _ctx)
    _ans_norm = v11.norm(q["answers"][0])
    _all_gold = {cid for g in q["gold_groups"] for cid in g}
    _valid_targets = [c["chunk_id"] for c in _ctx if c["chunk_id"] in _all_gold and _ans_norm in v11.norm(c["text"])]
    if not _valid_targets:
        _valid_targets = [_target["chunk_id"]]
    _rank = next(i for i, c in enumerate(_ctx) if c["chunk_id"] == _target["chunk_id"])
    _row = {
        "q_id": _qid, "source": q["source"], "split": q["split"], "title": q["title"],
        "question": q["question"], "gold_keys": q["gold_keys"],
        "contexts": [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]} for c in _ctx],
        "target": {"answer": q["answers"][0], "chunk_id": _target["chunk_id"]},
        "valid_target_chunks": _valid_targets,
        "provenance": {"target_rank": _rank, "answer_in_target": _in_target,
                       "natural_gold": _natural, "gold_inserted": _inserted},
    }
    OUT_ROWS[q["split"]].append(_row)
    _pending_buf.append(_row)
    _SCORES.clear()
    _built_this_run += 1
    if len(_pending_buf) >= 100:
        _flush_ckpt()
        _el = time.time() - _t
        _rem = len(TARGET_QUESTIONS) - (len(DONE_QIDS) + _built_this_run)
        _eta = (_el / max(1, _built_this_run)) * _rem
        print("[pC1] saved ckpt %d / %d (%.0f s, ETA %.0f s)" % (len(DONE_QIDS) + _built_this_run, len(TARGET_QUESTIONS), _el, _eta))

_flush_ckpt()
_files = {}
for _sp in ("train", "dev", "dpo_pool"):
    _p = os.path.join(PC1_OUT_DIR, _sp + ".jsonl")
    _tmp = _p + ".tmp"
    with open(_tmp, "w", encoding="utf-8") as _f:
        for _r in OUT_ROWS[_sp]:
            _f.write(json.dumps(_r, ensure_ascii=False) + "\n")
    os.replace(_tmp, _p)
    _files[_sp] = {"n": len(OUT_ROWS[_sp]), "sha256": hashlib.sha256(open(_p, "rb").read()).hexdigest()}

_manifest = {
    "policy": "pillarC_reader_teacher_v1",
    "corpus_revision": HF_REVISION,
    "reranker_model": RERANKER_MODEL,
    "reused_first_stage": SAVED_FS_PATH,
    "files": _files,
    "by_source": {s: dict(Counter(r["source"] for r in OUT_ROWS[s])) for s in ("train", "dev", "dpo_pool")},
    "natural_all_gold": {s: round(sum(all(r["provenance"]["natural_gold"]) for r in OUT_ROWS[s]) / max(1, len(OUT_ROWS[s])), 4)
                         for s in ("train", "dev", "dpo_pool")},
    "skips": dict(SKIPS),
    "seconds": round(time.time() - _t),
}
_mp = os.path.join(PC1_OUT_DIR, "manifest.json")
with open(_mp + ".tmp", "w", encoding="utf-8") as _f:
    json.dump(_manifest, _f, ensure_ascii=False, indent=2)
os.replace(_mp + ".tmp", _mp)
if os.path.isfile(CKPT_PATH):
    os.remove(CKPT_PATH)
print("PC1_READER_DATA_REPORT_BEGIN")
print(json.dumps(_manifest, ensure_ascii=False, indent=1))
print("PC1_READER_DATA_REPORT_END")
