# runner-job: pB1_planner_teacher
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
# # Pillar B1: 検索専用 Query-Planner 0.8B の教師データ作成（高速再利用版・約 1 分）（runner ジョブ）
#
# 作成済みの `pC1_reader_data/retrieval_metrics_per_question.json`（v19 実績のベース Ruri 1段目検索結果 4,824 問分）を再利用し、
# 8 GB のインデックスコピー・検索・リランクをすべて省略して約 1 分で `planner_data_v1/` を生成する。
# `pool_v2` の hop2・comp2・jemhop・single の 1段目上位 4 件から `{"need_hop2", "bridge_entity", "hop2_query"}` 教師を作成。公式の質問は読まない。

# %% [cell] pB1-01
# [pB1 fast_reuse] 保存済み v19 1段目 (pC1_reader_data/retrieval_metrics_per_question.json) を再利用し約1分で教師作成
import hashlib, json, os, shutil, time, types
from collections import Counter
from pathlib import Path
import numpy as np

try:
    from google.colab import drive, userdata
    drive.mount("/content/drive", force_remount=False)
    try:
        os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
    except Exception:
        pass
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
QP_OUT_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_sft/planner_data_v1"

if os.path.isfile(os.path.join(QP_OUT_DIR, "manifest.json")):
    raise FileExistsError("保存先がすでにある（上書き防止）: " + QP_OUT_DIR)
if not os.path.isfile(SAVED_FS_PATH):
    raise FileNotFoundError("保存済み1段目結果が見つからない: " + SAVED_FS_PATH)

exec(compile('"""How to pick the LLM contexts from the reranked candidates (retrieval side only).\n\nThe base pipeline takes the top CONTEXT_TOP_K chunks after reranking. For questions that need two\narticles, the second article is often in the 200 candidates but not in the top 5 (hop_v1:\narticles_all 0.658 in the top 5 vs 0.983 in the 200 candidates). These policies change only which\nreranked chunks are passed on; the order passed to the LLM stays the rerank order.\n\nPolicy keys:\n  k                 number of contexts (int >= 1)\n  max_per_article   at most this many chunks of one article (None = no cap); if the cap leaves fewer\n                    than k chunks, the skipped chunks fill the rest in rerank order\n  title_boost       True: articles whose title appears in the question get their best-ranked chunk\n                    first (at most max_boost articles), then the rest as above\n  max_boost         limit for title_boost (default 3)\n\nNo text is printed. Pure Python; used both locally (tests) and embedded in Colab notebooks.\n"""\nimport re\nimport unicodedata\n\nDEFAULT_POLICY = {"k": 5, "max_per_article": None, "title_boost": False, "max_boost": 3}\n_PAREN = re.compile(r"[\\(（][^()（）]*[\\)）]\\s*$")\n_SPACE = re.compile(r"\\s+")\n\n\ndef norm_text(s):\n    return _SPACE.sub("", unicodedata.normalize("NFKC", s or "")).lower()\n\n\ndef article_key(title):\n    """Identity of an article: the normalized chunk title."""\n    return norm_text(title)\n\n\ndef title_surface(title):\n    """The part of a title that can appear in a question: without a trailing parenthetical."""\n    return norm_text(_PAREN.sub("", unicodedata.normalize("NFKC", title or "")))\n\n\ndef check_policy(policy):\n    p = {**DEFAULT_POLICY, **(policy or {})}\n    unknown = set(p) - set(DEFAULT_POLICY)\n    if unknown:\n        raise ValueError("unknown policy keys: %s" % sorted(unknown))\n    if type(p["k"]) is not int or p["k"] < 1:\n        raise ValueError("policy k must be a positive int")\n    if p["max_per_article"] is not None and (type(p["max_per_article"]) is not int or p["max_per_article"] < 1):\n        raise ValueError("policy max_per_article must be None or a positive int")\n    if type(p["title_boost"]) is not bool:\n        raise ValueError("policy title_boost must be True or False")\n    if type(p["max_boost"]) is not int or p["max_boost"] < 1:\n        raise ValueError("policy max_boost must be a positive int")\n    return p\n\n\ndef policy_tag(policy):\n    p = check_policy(policy)\n    cap = "n" if p["max_per_article"] is None else str(p["max_per_article"])\n    tag = "k%d-c%s-t%d" % (p["k"], cap, int(p["title_boost"]))\n    return tag + ("-b%d" % p["max_boost"] if p["title_boost"] and p["max_boost"] != 3 else "")\n\n\ndef boosted_articles(question, titles, max_boost=3):\n    """Article keys whose title surface appears in the question, longest first.\n\n    A matched surface that is part of a longer matched surface is dropped (e.g. a short title\n    inside a longer one). Surfaces shorter than 2 characters are ignored.\n    """\n    q = norm_text(question)\n    surfaces = {}\n    for t in titles:\n        s = title_surface(t)\n        if len(s) >= 2 and s in q:\n            surfaces.setdefault(s, set()).add(article_key(t))\n    kept = [s for s in surfaces if not any(s != o and s in o for o in surfaces)]\n    kept.sort(key=lambda s: (-len(s), q.find(s)))\n    out = []\n    for s in kept:\n        for key in sorted(surfaces[s]):\n            if key not in out:\n                out.append(key)\n    return out[:max_boost]\n\n\ndef select_indices(question, titles, policy):\n    """titles: chunk titles in rerank order. Returns selected positions, in rerank order."""\n    p = check_policy(policy)\n    k, cap = min(p["k"], len(titles)), p["max_per_article"]\n    keys = [article_key(t) for t in titles]\n    chosen, count = [], {}\n\n    def take(i):\n        chosen.append(i)\n        count[keys[i]] = count.get(keys[i], 0) + 1\n\n    if p["title_boost"]:\n        for key in boosted_articles(question, titles, p["max_boost"]):\n            if len(chosen) >= k:\n                break\n            take(keys.index(key))\n    for i in range(len(titles)):\n        if len(chosen) >= k:\n            break\n        if i in chosen or (cap is not None and count.get(keys[i], 0) >= cap):\n            continue\n        take(i)\n    for i in range(len(titles)):   # the cap left too few: fill with the skipped chunks\n        if len(chosen) >= k:\n            break\n        if i not in chosen:\n            take(i)\n    return sorted(chosen)\n\n\ndef select_contexts(question, ranked, policy):\n    """ranked: dicts with at least \'title\', in rerank order. Returns the chosen dicts in rerank order."""\n    return [ranked[i] for i in select_indices(question, [c["title"] for c in ranked], policy)]\n\n\ndef policy_grid(ks=(5, 7, 10), caps=(None, 2, 1), boosts=(False, True)):\n    return [check_policy({"k": k, "max_per_article": c, "title_boost": b}) for k in ks for c in caps for b in boosts]\n', "tools/context_selection.py", "exec"), globals())
_TIDF = {"__name__": "title_idf", "article_key": article_key, "norm_text": norm_text, "title_surface": title_surface}
exec(compile('"""IDF-weighted title matching and section_heading formatting for retrieval & reranking (Pillar A1 + A2).\n\nProblems addressed in v14:\n  1. TitleMatcher (tools/bridge_retrieval.py) has no document-frequency (DF) filter and ranks\n     matches strictly by surface length. High-DF generic Wikipedia titles (e.g. long common\n     nouns or country/media names) fill the 12-candidate link cap and push out specific 2-5 char\n     proper nouns (people, places, works).\n  2. Distributed chunks include `section_heading`, which v14 drops when scoring with the reranker\n     (`title + "\\\\n" + text`). Including `section_heading` in the reranker scoring text improves\n     paragraph selection without touching `generation_inputs` (chunk text stays completely intact).\n\nAll operations are deterministic, mechanical, and use only the distributed corpus chunks.\nPure Python, prints nothing.\n"""\nimport math\nimport re\nfrom collections import Counter\n\ntry:\n    from tools.context_selection import article_key, norm_text, title_surface\nexcept ImportError:\n    pass\n\n_NUMERIC = re.compile(r"^[0-9０-９年月日世紀代\\-‐–—~〜.,%％]+$")\n_SENT_SPLIT = re.compile(r"[。！？\\n]+")\n_CONTENT_RUN = re.compile(r"[一-龥ァ-ヴーa-z0-9]{2,}")\n\nDF_VERSION = "title_df_v1"\nDEFAULT_MAX_DF_RATIO = 0.005     # >0.5% of sampled chunks -> generic stop title for link expansion\nDEFAULT_SAMPLE_STRIDE = 20       # every 20th chunk (~50k of 1M chunks) -> fast & accurate DF estimate\nSAME_SENT_BONUS = 1.5            # boost for link candidate in a sentence overlapping question content\n\n\ndef rerank_text(chunk):\n    """Text passed to the reranker only: adds section_heading if present. Never edits chunk[\'text\']."""\n    heading = (chunk.get("section_heading") or "").strip()\n    title = chunk.get("title") or ""\n    head = ("%s - %s" % (title, heading)) if heading else title\n    return "%s\\n%s" % (head, chunk.get("text") or "")\n\n\ndef _build_surface_tables(titles, min_chars=2, max_chars=40):\n    """Returns (surfaces: {surface: set(article_keys)}, prefix2: {2-char prefix: sorted lengths desc})."""\n    surfaces = {}\n    for key, title in titles.items():\n        s = title_surface(title)\n        if min_chars <= len(s) <= max_chars and not _NUMERIC.match(s):\n            surfaces.setdefault(s, set()).add(key)\n    prefix2_lens = {}\n    for s in surfaces:\n        prefix2_lens.setdefault(s[:2], set()).add(len(s))\n    prefix2 = {p: sorted(lens, reverse=True) for p, lens in prefix2_lens.items()}\n    return surfaces, prefix2\n\n\ndef _scan_non_overlapping(body, surfaces, prefix2):\n    """Fast longest-match-first scan using 2-char prefix index. Returns [(length, pos, surface)]."""\n    n_body = len(body)\n    if n_body < 2 or not prefix2:\n        return []\n    hits = []\n    used = bytearray(n_body)\n    # Collect candidate matches via prefix2, then resolve longest-first greedily\n    cands = []\n    for i in range(n_body - 1):\n        lens = prefix2.get(body[i:i + 2])\n        if not lens:\n            continue\n        for ln in lens:\n            if i + ln <= n_body:\n                s = body[i:i + ln]\n                if s in surfaces:\n                    cands.append((ln, i, s))\n                    break   # longest match starting at i\n    cands.sort(key=lambda h: (-h[0], h[1]))\n    for ln, i, s in cands:\n        if any(used[i:i + ln]):\n            continue\n        used[i:i + ln] = b"\\x01" * ln\n        hits.append((ln, i, s))\n    return hits\n\n\ndef compute_title_df(titles, chunk_iter, sample_stride=DEFAULT_SAMPLE_STRIDE, min_chars=2, max_chars=40):\n    """Counts in how many sampled chunks each title surface appears.\n\n    chunk_iter: iterable of (chunk_id, title, text) (or chunk dicts).\n    Returns {"version", "sample_stride", "n_sampled", "min_chars", "max_chars", "df": {surface: count}}.\n    """\n    surfaces, prefix2 = _build_surface_tables(titles, min_chars=min_chars, max_chars=max_chars)\n    df = Counter()\n    n_sampled = 0\n    for item in chunk_iter:\n        if isinstance(item, dict):\n            cid, text = int(item["chunk_id"]), item.get("text") or ""\n        else:\n            cid, _, text = item\n            cid = int(cid)\n        if sample_stride > 1 and (cid % sample_stride != 0):\n            continue\n        n_sampled += 1\n        body = norm_text(text)\n        seen_in_chunk = {s for _, _, s in _scan_non_overlapping(body, surfaces, prefix2)}\n        for s in seen_in_chunk:\n            df[s] += 1\n    return {\n        "version": DF_VERSION,\n        "sample_stride": int(sample_stride),\n        "n_sampled": int(n_sampled),\n        "min_chars": int(min_chars),\n        "max_chars": int(max_chars),\n        "df": dict(df),\n    }\n\n\ndef _question_terms(question):\n    """Content character runs (Kanji / Katakana / alnum >= 2 chars) from normalized question."""\n    q = norm_text(question)\n    if not q:\n        return set()\n    return set(_CONTENT_RUN.findall(q))\n\n\nclass IDFTitleMatcher:\n    """Drop-in upgrade to bridge_retrieval.TitleMatcher with DF stop filtering and IDF ranking."""\n\n    def __init__(self, titles, df_stats=None, min_chars=2, max_chars=40,\n                 max_df_ratio=DEFAULT_MAX_DF_RATIO, min_stop_df=5):\n        self.surfaces, self.prefix2 = _build_surface_tables(titles, min_chars=min_chars, max_chars=max_chars)\n        self.max_df_ratio = float(max_df_ratio)\n        self.min_stop_df = int(min_stop_df)\n        if df_stats and df_stats.get("n_sampled", 0) > 0:\n            self.n_sampled = int(df_stats["n_sampled"])\n            self.df = dict(df_stats.get("df") or {})\n        else:\n            self.n_sampled = 0\n            self.df = {}\n\n    def df_ratio(self, surface):\n        if self.n_sampled <= 0:\n            return 0.0\n        return self.df.get(surface, 0) / self.n_sampled\n\n    def is_stop(self, surface):\n        cnt = self.df.get(surface, 0)\n        return self.n_sampled > 0 and cnt >= self.min_stop_df and (cnt / self.n_sampled) > self.max_df_ratio\n\n    def idf(self, surface):\n        if self.n_sampled <= 0:\n            return 1.0\n        return math.log((self.n_sampled + 1.0) / (self.df.get(surface, 0) + 1.0))\n\n    def find_qtitle(self, text, limit=None, exclude=()):\n        """Article keys named in a question: non-stop first, then IDF-weighted score (specific proper nouns win)."""\n        body = norm_text(text)\n        hits = _scan_non_overlapping(body, self.surfaces, self.prefix2)\n        scored = []\n        for ln, pos, s in hits:\n            stop = self.is_stop(s)\n            score = self.idf(s) * (1.0 + 0.08 * min(ln, 12))\n            scored.append((stop, -score, -ln, pos, s))\n        scored.sort()\n        out = []\n        excl = set(exclude)\n        for _, _, _, _, s in scored:\n            for key in sorted(self.surfaces[s]):\n                if key not in out and key not in excl:\n                    out.append(key)\n        return out[:limit] if limit is not None else out\n\n    def find(self, text, limit=None, exclude=()):\n        """Default find: compatible with bridge_retrieval.TitleMatcher.find, using IDF prioritization."""\n        return self.find_qtitle(text, limit=limit, exclude=exclude)\n\n    def find_links(self, text, question="", limit=None, exclude=(), drop_stop=True,\n                   same_sent_bonus=SAME_SENT_BONUS):\n        """Article keys linked inside a chunk: drops high-DF generic titles, ranks by IDF + question-sentence overlap."""\n        q_terms = _question_terms(question)\n        sents = [s for s in _SENT_SPLIT.split(text or "") if s.strip()]\n        if not sents:\n            sents = [text or ""]\n        best_by_surface = {}   # surface -> (score, length, first_pos)\n        offset = 0\n        for sent in sents:\n            body = norm_text(sent)\n            overlap = bool(q_terms and any(t in body for t in q_terms))\n            bonus = same_sent_bonus if overlap else 0.0\n            for ln, pos, s in _scan_non_overlapping(body, self.surfaces, self.prefix2):\n                if drop_stop and self.is_stop(s):\n                    continue\n                sc = self.idf(s) + bonus\n                gpos = offset + pos\n                prev = best_by_surface.get(s)\n                if prev is None or (sc, ln, -gpos) > (prev[0], prev[1], -prev[2]):\n                    best_by_surface[s] = (sc, ln, gpos)\n            offset += len(body) + 1\n        ranked = sorted(best_by_surface.items(), key=lambda kv: (-kv[1][0], -kv[1][1], kv[1][2], kv[0]))\n        out = []\n        excl = set(exclude)\n        for s, _ in ranked:\n            for key in sorted(self.surfaces[s]):\n                if key not in out and key not in excl:\n                    out.append(key)\n        return out[:limit] if limit is not None else out\n\n    def resolve(self, text, limit=1):\n        """Exact title surface first (even if stop), else IDF-weighted find_qtitle."""\n        s = title_surface(text)\n        if s in self.surfaces:\n            return sorted(self.surfaces[s])[:limit]\n        return self.find_qtitle(text, limit=limit)\n\n\ndef idf_link_candidates(sources, matcher, key_of, question="", exclude=(), limit=12, per_source=8, drop_stop=True):\n    """Drop-in replacement for bridge_link.link_candidates using IDF filtering and sentence-overlap priority."""\n    out, skip = [], set(exclude)\n    for c in sources:\n        own = key_of(c["title"])\n        found = matcher.find_links(c["text"], question=question, limit=per_source,\n                                   exclude=skip | {own}, drop_stop=drop_stop)\n        for key in found:\n            if key not in out:\n                out.append(key)\n                if len(out) >= limit:\n                    return out\n    return out\n', "tools/title_idf.py", "exec"), _TIDF)
tidf = types.SimpleNamespace(**_TIDF)
_QP = {"__name__": "query_planner", "article_key": article_key, "norm_text": norm_text,
       "title_surface": title_surface, "rerank_text": tidf.rerank_text}
exec(compile('"""Search-stage Query-Planner 0.8B helpers (Pillar B).\n\nRule compliance (public Q&A #39, #43, #60, #61):\n  * Runs strictly in the retrieval stage (before Step 6.2), and releases VRAM completely before\n    Step 7.2 launches the answering LLM (never two LLMs loaded simultaneously).\n  * Fixed instruction + retrieved chunks + question only (zero few-shot examples: Q&A #43).\n  * Planner output is used ONLY to pick search queries / article candidates; it is NEVER placed\n    into `generation_inputs` chunk text.\n\nPure Python, prints nothing.\n"""\nimport json\nimport re\nimport unicodedata\n\ntry:\n    from tools.context_selection import article_key, norm_text, title_surface\n    from tools.title_idf import rerank_text\nexcept ImportError:\n    pass\n\nPLANNER_POLICY = "pillarB_query_planner_v1"\nPLANNER_SCHEMA = {\n    "type": "object",\n    "properties": {\n        "need_hop2": {"type": "boolean"},\n        "bridge_entity": {"type": "string"},\n        "hop2_query": {"type": "string"},\n    },\n    "required": ["need_hop2", "bridge_entity", "hop2_query"],\n    "additionalProperties": False,\n}\n_PAREN = re.compile(r"\\s*[（(][^（()）]*[)）]\\s*$")\n_QUOTES = "「」『』\\"\'“”‘’()（）[]【】"\n\n\ndef _raw_title(title):\n    return _PAREN.sub("", unicodedata.normalize("NFKC", title or "")).strip()\n\n\ndef planner_prompt(question, first_chunks, max_chars=450, max_chunks=4):\n    """Fixed instruction + top first-stage chunks + question (no examples: Q&A #43)."""\n    blocks = []\n    for idx, c in enumerate(first_chunks[:max_chunks], 1):\n        heading = (c.get("section_heading") or "").strip()\n        head = ("%s - %s" % (c["title"], heading)) if heading else c["title"]\n        blocks.append("[%d] %s\\n%s" % (idx, head, (c.get("text") or "")[:max_chars]))\n    docs = "\\n\\n".join(blocks)\n    return (\n        "次の質問と1段目の検索資料を読んでください。\\n"\n        "この質問に答えるために別の Wikipedia 記事を追加で検索する必要があるかを判定し、JSONだけを返してください。\\n"\n        "キーは need_hop2 (true または false)、bridge_entity (次に調べるべき記事名、不要なら空文字)、"\n        "hop2_query (追加検索用の短い単一質問文、不要なら空文字) の3つです。\\n"\n        \'形式: {"need_hop2":true,"bridge_entity":"記事名","hop2_query":"検索文"}\\n\\n\'\n        "資料:\\n" + docs + "\\n\\n質問: " + question\n    )\n\n\ndef parse_planner_output(raw, max_entity_chars=40, max_query_chars=120):\n    """Parses Query-Planner JSON output safely. Returns normalized dict."""\n    default = {"need_hop2": False, "bridge_entity": "", "hop2_query": ""}\n    if not isinstance(raw, str) or not raw.strip():\n        return default\n    try:\n        payload = json.loads(raw.strip())\n    except ValueError:\n        return default\n    if not isinstance(payload, dict):\n        return default\n    need = bool(payload.get("need_hop2", False))\n    ent = payload.get("bridge_entity") if isinstance(payload.get("bridge_entity"), str) else ""\n    qry = payload.get("hop2_query") if isinstance(payload.get("hop2_query"), str) else ""\n    ent = unicodedata.normalize("NFKC", ent).strip().strip(_QUOTES).strip()[:max_entity_chars]\n    qry = unicodedata.normalize("NFKC", qry).strip().strip(_QUOTES).strip()[:max_query_chars]\n    if not need or (not ent and not qry):\n        return default\n    if not qry and ent:\n        qry = ent\n    return {"need_hop2": True, "bridge_entity": ent, "hop2_query": qry}\n\n\ndef build_planner_target(row, first_chunks, article_titles=None):\n    """Mechanically builds Query-Planner supervision target from a pool_v2 row."""\n    src = row.get("source")\n    first_keys = {article_key(c["title"]) for c in first_chunks[:4]}\n    titles = article_titles or {}\n\n    if src == "hop2":\n        bridge = _raw_title(row.get("bridge") or "")\n        q2 = (row.get("r2_question") or "").strip()\n        if bridge and q2:\n            return {"need_hop2": True, "bridge_entity": bridge, "hop2_query": q2}\n        return None\n\n    if src == "comp2":\n        keys = row.get("keys") or []\n        r_qs = [row.get("r1_question") or "", row.get("r2_question") or ""]\n        hops = row.get("hops") or []\n        missing = [(k, h.get("title") or titles.get(k, k), q)\n                   for k, h, q in zip(keys, hops, r_qs) if k not in first_keys and q]\n        if missing:\n            _, t_miss, q_miss = missing[0]\n            return {"need_hop2": True, "bridge_entity": _raw_title(t_miss), "hop2_query": q_miss.strip()}\n        return {"need_hop2": False, "bridge_entity": "", "hop2_query": ""}\n\n    if src == "jemhop":\n        derivs = row.get("derivations") or []\n        keys = row.get("keys") or []\n        if row.get("type") == "compositional" and len(derivs) >= 2:\n            d2 = derivs[-1]\n            subj = _raw_title(d2.get("subject") or "")\n            rel = (d2.get("relation") or "").strip()\n            if subj and rel:\n                return {"need_hop2": True, "bridge_entity": subj, "hop2_query": "%sの%sは何ですか？" % (subj, rel)}\n            return None\n        # comparison JEMHopQA\n        missing = [(k, d) for k, d in zip(keys, derivs) if k not in first_keys]\n        if missing:\n            _, d = missing[0]\n            subj = _raw_title(d.get("subject") or "")\n            rel = (d.get("relation") or "").strip()\n            if subj and rel:\n                return {"need_hop2": True, "bridge_entity": subj, "hop2_query": "%sの%sは何ですか？" % (subj, rel)}\n            return None\n        return {"need_hop2": False, "bridge_entity": "", "hop2_query": ""}\n\n    if src == "single":\n        return {"need_hop2": False, "bridge_entity": "", "hop2_query": ""}\n\n    return None\n\n\ndef assemble_with_planner(bridge, para, first, expanded_title, planner_entity_chunks, planner_search_chunks,\n                          keys_by_kind, plan, k=8):\n    """Adaptive context assembly combining Pillar A (v14+IDF+section_heading) and Pillar B (Query-Planner).\n\n    When plan[\'need_hop2\'] is False: falls back identically to v14/v21b (`k=8, first=4, qtitle=2, link=2`).\n    When plan[\'need_hop2\'] is True:  reserves slots for planner_entity (1) + planner_search (1) alongside\n      first (3), qtitle (2), and link (1, plus fallback for any unused planner slot), always returning k chunks\n      ordered by original-question reranker score (`score`).\n    """\n    if not plan.get("need_hop2"):\n        pol = {"k": k, "first": min(4, k), "qtitle": 2, "link": 2}\n        return para.assemble_sel(bridge, first, expanded_title, pol, keys_by_kind)\n\n    chosen, seen = [], set()\n\n    def take(c):\n        if len(chosen) < k and c["chunk_id"] not in seen:\n            chosen.append(c)\n            seen.add(c["chunk_id"])\n            return True\n        return False\n\n    # 1. Top 3 first-stage chunks\n    for c in first[:3]:\n        take(c)\n\n    # 2. Up to 2 qtitle articles (best chunk by title + orig_question `sel`)\n    for key in (keys_by_kind.get("qtitle") or [])[:2]:\n        ranked = sorted(expanded_title.get(key, []), key=lambda c: (-c.get("sel", c["score"]), c["chunk_id"]))\n        for c in ranked:\n            if take(c):\n                break\n\n    # 3. Planner bridge_entity best chunk (by hop2_query `sel`)\n    for c in sorted(planner_entity_chunks or [], key=lambda c: (-c.get("sel", c["score"]), c["chunk_id"])):\n        if take(c):\n            break\n\n    # 4. Planner 2nd-stage full-search best chunk (BM25+Ruri ranked by hop2_query `sel`)\n    for c in sorted(planner_search_chunks or [], key=lambda c: (-c.get("sel", c["score"]), c["chunk_id"])):\n        if take(c):\n            break\n\n    # 5. IDF link articles to fill remaining slots (at least 1, up to 2 if planner slot was empty/duplicate)\n    for key in (keys_by_kind.get("link") or [])[:2]:\n        if len(chosen) >= k:\n            break\n        ranked = sorted(expanded_title.get(key, []), key=lambda c: (-c.get("sel", c["score"]), c["chunk_id"]))\n        for c in ranked:\n            if take(c):\n                break\n\n    # 6. Pad from remaining first-stage chunks if still < k\n    for c in first[3:]:\n        if len(chosen) >= k:\n            break\n        take(c)\n\n    return sorted(chosen, key=lambda c: (-c["score"], c["chunk_id"]))\n', "tools/query_planner.py", "exec"), _QP)
qp = types.SimpleNamespace(**_QP)

# 1) Copy ONLY chunks + chunk_offsets.npy from Drive cache (skips 8 GB dense/BM25 indexes)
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
    print("[pB1] copied chunks+offsets from Drive cache (%.0f s)" % (time.time() - _t0))
else:
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    import huggingface_hub.constants as _hfc
    _hfc.HF_HUB_DISABLE_XET = True
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=HF_REPO, repo_type="dataset", revision=HF_REVISION, local_dir=LOCAL_DATA,
                      allow_patterns=["data/chunks/chunks-*.jsonl", "index/chunk_offsets.npy"],
                      token=os.environ.get("HF_TOKEN"), max_workers=2, etag_timeout=30)
    print("[pB1] downloaded chunks+offsets from HF (%.0f s)" % (time.time() - _t0))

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


# 2) Load saved v19 1st-stage reranked_ids and match against pool_v2 rows
_saved_rows = json.loads(Path(SAVED_FS_PATH).read_text(encoding="utf-8"))
RERANKED_IDS = {r["q_id"]: r["reranked_ids"] for r in _saved_rows if r.get("reranked_ids")}
print("[pB1] loaded saved v19 1st-stage reranked_ids:", len(RERANKED_IDS))

ARTICLE_INDEX_PATH = os.path.join(DRIVE_ROOT, "LLM講座最終コンペ_validation", "eval_sets",
                                  "article_index_%s.json" % HF_REVISION[:12])
with open(ARTICLE_INDEX_PATH, encoding="utf-8") as _f:
    ARTICLE_INDEX = json.load(_f)


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _h(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


QP_LIMITS = {
    "hop2_train": None, "comp2_train": None, "jemhop_train": None, "single_train": 1500,
    "hop2_dev": 120, "comp2_dev": 60, "jemhop_dev": None, "single_dev": 100,
}

_t = time.time()
_by_split = {"train": [], "dev": []}
_skips = Counter()
for _split in ("train", "dev"):
    for _src in ("hop2", "comp2", "jemhop", "single"):
        _rows = _read_jsonl(os.path.join(POOL_V2_DIR, "%s_%s.jsonl" % (_src, _split)))
        _rows.sort(key=lambda r: _h(str(r["id"])))
        _lim = QP_LIMITS["%s_%s" % (_src, _split)]
        _taken = 0
        for _r in _rows:
            if _lim is not None and _taken >= _lim:
                break
            _qid = "%s:%s" % (_src, _r["id"])
            _rids = RERANKED_IDS.get(_qid)
            if not _rids:
                _skips["not_in_saved_fs"] += 1
                continue
            _fs = get_chunks(_rids[:4])
            if not _fs:
                _skips["no_first_stage"] += 1
                continue
            _q = {**_r, "q_id": _qid, "source": _src, "split": _split}
            _tgt = qp.build_planner_target(_q, _fs, article_titles=ARTICLE_INDEX["titles"])
            if _tgt is None:
                _skips["no_target"] += 1
                continue
            _prompt = qp.planner_prompt(_r["question"], _fs)
            _tgt_json = json.dumps(_tgt, ensure_ascii=False, separators=(",", ":"))
            _by_split[_split].append({
                "q_id": _qid, "source": _src, "split": _split,
                "prompt": _prompt, "target": _tgt, "target_json": _tgt_json,
            })
            _taken += 1

os.makedirs(QP_OUT_DIR, exist_ok=True)
_files = {}
for _sp in ("train", "dev"):
    _p = os.path.join(QP_OUT_DIR, _sp + ".jsonl")
    _tmp = _p + ".tmp"
    with open(_tmp, "w", encoding="utf-8") as _f:
        for _r in _by_split[_sp]:
            _f.write(json.dumps(_r, ensure_ascii=False) + "\n")
    os.replace(_tmp, _p)
    _files[_sp] = {"n": len(_by_split[_sp]), "sha256": hashlib.sha256(open(_p, "rb").read()).hexdigest()}

_manifest = {
    "policy": qp.PLANNER_POLICY,
    "corpus_revision": HF_REVISION,
    "reranker_model": "cl-nagoya/ruri-v3-reranker-310m",
    "reused_first_stage": SAVED_FS_PATH,
    "files": _files,
    "by_source": {s: dict(Counter(r["source"] for r in _by_split[s])) for s in ("train", "dev")},
    "need_hop2_rate": {s: round(sum(r["target"]["need_hop2"] for r in _by_split[s]) / max(1, len(_by_split[s])), 4)
                       for s in ("train", "dev")},
    "skips": dict(_skips),
    "seconds": round(time.time() - _t),
}
_mp = os.path.join(QP_OUT_DIR, "manifest.json")
with open(_mp + ".tmp", "w", encoding="utf-8") as _f:
    json.dump(_manifest, _f, ensure_ascii=False, indent=2)
os.replace(_mp + ".tmp", _mp)
print("PLANNER_DATA_REPORT_BEGIN")
print(json.dumps(_manifest, ensure_ascii=False, indent=1))
print("PLANNER_DATA_REPORT_END")
