# runner-job: pB3_eval_ab_and_merge
# runner-gpu: L4
# source: tools/build_pb3_eval.py（tools の builder が生成。編集しない）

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
# # Pillar B3: 柱B（Query-Planner 0.8B）× 案2（v19+v23_dpo モデルマージ）横並び代理評価（hop_v1 117問 + covered319 319問）
#
# 公開データ `hop_v1`（117 問）と `covered319_v1`（319 問）のみで以下を横並び比較する（公式質問は一切読まない）:
# 1. `v19`（`2611211100`）と `v23_dpo`（`reader_dpo_2611232025`）の線形マージ 2 種（`70/30`, `50/50`）を作成・保存
# 2. 検索 2 通り: `v19` 検索（ベース Ruri・見出しなし・`k8-f4-q2-l2`） vs `v22` 検索（`v19` ＋ 柱B Query-Planner 0.8B）
# 3. 読み手 4 通り: `v19` / `v23_merged` / `v19dpo_7030` / `v19dpo_5050` を両検索条件で評価（2×4 = 8 条件）
# 保存先: `LLM講座最終コンペ_sft/pB3_ab_eval_report.json`

# %% [markdown]
# ## 0. 環境セットアップ（実行後にセッションを再起動）

# %% [markdown]
# ## 1. 設定
# 最初のセルの `MODEL_CHOICE`（`'sft'` のときは `SFT_RUN_ID` も）だけを変える。検索・生成の設定は 2611081427_01・_03 と同じなので、ほかのセルは変えない。

# %% [cell] pb3-04
# [multihop modules] tools/context_selection.py と tools/hop_context.py をそのまま埋め込んだもの（編集不要）
exec(compile('"""How to pick the LLM contexts from the reranked candidates (retrieval side only).\n\nThe base pipeline takes the top CONTEXT_TOP_K chunks after reranking. For questions that need two\narticles, the second article is often in the 200 candidates but not in the top 5 (hop_v1:\narticles_all 0.658 in the top 5 vs 0.983 in the 200 candidates). These policies change only which\nreranked chunks are passed on; the order passed to the LLM stays the rerank order.\n\nPolicy keys:\n  k                 number of contexts (int >= 1)\n  max_per_article   at most this many chunks of one article (None = no cap); if the cap leaves fewer\n                    than k chunks, the skipped chunks fill the rest in rerank order\n  title_boost       True: articles whose title appears in the question get their best-ranked chunk\n                    first (at most max_boost articles), then the rest as above\n  max_boost         limit for title_boost (default 3)\n\nNo text is printed. Pure Python; used both locally (tests) and embedded in Colab notebooks.\n"""\nimport re\nimport unicodedata\n\nDEFAULT_POLICY = {"k": 5, "max_per_article": None, "title_boost": False, "max_boost": 3}\n_PAREN = re.compile(r"[\\(（][^()（）]*[\\)）]\\s*$")\n_SPACE = re.compile(r"\\s+")\n\n\ndef norm_text(s):\n    return _SPACE.sub("", unicodedata.normalize("NFKC", s or "")).lower()\n\n\ndef article_key(title):\n    """Identity of an article: the normalized chunk title."""\n    return norm_text(title)\n\n\ndef title_surface(title):\n    """The part of a title that can appear in a question: without a trailing parenthetical."""\n    return norm_text(_PAREN.sub("", unicodedata.normalize("NFKC", title or "")))\n\n\ndef check_policy(policy):\n    p = {**DEFAULT_POLICY, **(policy or {})}\n    unknown = set(p) - set(DEFAULT_POLICY)\n    if unknown:\n        raise ValueError("unknown policy keys: %s" % sorted(unknown))\n    if type(p["k"]) is not int or p["k"] < 1:\n        raise ValueError("policy k must be a positive int")\n    if p["max_per_article"] is not None and (type(p["max_per_article"]) is not int or p["max_per_article"] < 1):\n        raise ValueError("policy max_per_article must be None or a positive int")\n    if type(p["title_boost"]) is not bool:\n        raise ValueError("policy title_boost must be True or False")\n    if type(p["max_boost"]) is not int or p["max_boost"] < 1:\n        raise ValueError("policy max_boost must be a positive int")\n    return p\n\n\ndef policy_tag(policy):\n    p = check_policy(policy)\n    cap = "n" if p["max_per_article"] is None else str(p["max_per_article"])\n    tag = "k%d-c%s-t%d" % (p["k"], cap, int(p["title_boost"]))\n    return tag + ("-b%d" % p["max_boost"] if p["title_boost"] and p["max_boost"] != 3 else "")\n\n\ndef boosted_articles(question, titles, max_boost=3):\n    """Article keys whose title surface appears in the question, longest first.\n\n    A matched surface that is part of a longer matched surface is dropped (e.g. a short title\n    inside a longer one). Surfaces shorter than 2 characters are ignored.\n    """\n    q = norm_text(question)\n    surfaces = {}\n    for t in titles:\n        s = title_surface(t)\n        if len(s) >= 2 and s in q:\n            surfaces.setdefault(s, set()).add(article_key(t))\n    kept = [s for s in surfaces if not any(s != o and s in o for o in surfaces)]\n    kept.sort(key=lambda s: (-len(s), q.find(s)))\n    out = []\n    for s in kept:\n        for key in sorted(surfaces[s]):\n            if key not in out:\n                out.append(key)\n    return out[:max_boost]\n\n\ndef select_indices(question, titles, policy):\n    """titles: chunk titles in rerank order. Returns selected positions, in rerank order."""\n    p = check_policy(policy)\n    k, cap = min(p["k"], len(titles)), p["max_per_article"]\n    keys = [article_key(t) for t in titles]\n    chosen, count = [], {}\n\n    def take(i):\n        chosen.append(i)\n        count[keys[i]] = count.get(keys[i], 0) + 1\n\n    if p["title_boost"]:\n        for key in boosted_articles(question, titles, p["max_boost"]):\n            if len(chosen) >= k:\n                break\n            take(keys.index(key))\n    for i in range(len(titles)):\n        if len(chosen) >= k:\n            break\n        if i in chosen or (cap is not None and count.get(keys[i], 0) >= cap):\n            continue\n        take(i)\n    for i in range(len(titles)):   # the cap left too few: fill with the skipped chunks\n        if len(chosen) >= k:\n            break\n        if i not in chosen:\n            take(i)\n    return sorted(chosen)\n\n\ndef select_contexts(question, ranked, policy):\n    """ranked: dicts with at least \'title\', in rerank order. Returns the chosen dicts in rerank order."""\n    return [ranked[i] for i in select_indices(question, [c["title"] for c in ranked], policy)]\n\n\ndef policy_grid(ks=(5, 7, 10), caps=(None, 2, 1), boosts=(False, True)):\n    return [check_policy({"k": k, "max_per_article": c, "title_boost": b}) for k in ks for c in caps for b in boosts]\n', 'tools/context_selection.py', 'exec'), globals())
exec(compile('"""Multi-article context selection: title links and a second-stage rerank (retrieval side only).\n\nhop_v1 shows that the second article of a compositional question is usually among the 200 reranked\ncandidates (94.6%) but not in the top 5 (43.2%). Two mechanical ways to pull it up, both picking\nfrom the same reranked candidates (no new corpus search, no LLM call):\n\n  link   Title links (idea of Asai et al. 2020 / HippoRAG): candidate articles whose title appears\n         in the text of the top `link_from` reranked chunks get their best-ranked chunk added\n         (at most `link` articles, best rerank rank first). "X の監督は Y" in the first chunk pulls up\n         the article Y.\n  hop2   Second-stage rerank (idea of MDR, Xiong et al. 2021): the candidates are scored again by the\n         reranker with query2 = question + a seed chunk (title and text). The seeds are the top\n         `hop2_seeds` reranked chunks (MDR keeps a beam of first hops for the same reason: the top-1\n         chunk can be wrong). Per seed, chunks of the seed\'s own article are ignored; per candidate\n         the best score over the seeds counts. The best `hop2` chunks of articles not chosen yet are\n         added.\n\nOrder of picking: question-title boost (tools/context_selection.py) -> the top-1 chunk -> links ->\nsecond stage -> the rest in rerank order with the per-article cap -> skipped chunks if still short.\nThe chosen chunks are passed to the LLM in rerank order, like context_selection.\n\nPure Python, no text printed. In Colab the context_selection module is exec\'d into globals first.\n"""\ntry:   # local tests; in Colab these names are already globals\n    from tools.context_selection import DEFAULT_POLICY, article_key, boosted_articles, check_policy, norm_text, \\\n        policy_tag, title_surface\nexcept ImportError:\n    pass\n\nHOP_DEFAULT = {**DEFAULT_POLICY, "link": 0, "link_from": 1, "min_link_chars": 2, "hop2": 0, "hop2_seeds": 1}\n\n\ndef check_hop_policy(policy):\n    p = {**HOP_DEFAULT, **(policy or {})}\n    unknown = set(p) - set(HOP_DEFAULT)\n    if unknown:\n        raise ValueError("unknown policy keys: %s" % sorted(unknown))\n    base = check_policy({k: p[k] for k in DEFAULT_POLICY})\n    for key, low in (("link", 0), ("link_from", 1), ("min_link_chars", 1), ("hop2", 0), ("hop2_seeds", 1)):\n        if type(p[key]) is not int or p[key] < low:\n            raise ValueError("policy %s must be an int >= %d" % (key, low))\n    return {**base, **{k: p[k] for k in HOP_DEFAULT if k not in DEFAULT_POLICY}}\n\n\ndef hop_policy_tag(policy):\n    p = check_hop_policy(policy)\n    tag = policy_tag({k: p[k] for k in DEFAULT_POLICY})\n    if p["link"]:\n        tag += "-l%df%d" % (p["link"], p["link_from"]) + ("m%d" % p["min_link_chars"] if p["min_link_chars"] != 2 else "")\n    if p["hop2"]:\n        tag += "-h%d" % p["hop2"] + ("s%d" % p["hop2_seeds"] if p["hop2_seeds"] != 1 else "")\n    return tag\n\n\ndef needs_hop2(policies):\n    return any(check_hop_policy(p)["hop2"] for p in policies)\n\n\ndef hop2_seed_count(policies):\n    """How many seeds the second stage must score (0 when no policy uses it)."""\n    return max([check_hop_policy(p)["hop2_seeds"] for p in policies if check_hop_policy(p)["hop2"]] or [0])\n\n\ndef hop2_order(titles, seed_scores, seeds):\n    """Candidate positions by the best second-stage score over the first `seeds` seeds.\n\n    seed_scores[j]: scores of all candidates for query2 built from the candidate at position j.\n    A seed does not vote for chunks of its own article.\n    """\n    keys = [article_key(t) for t in titles]\n    use = min(seeds, len(seed_scores))\n    best = []\n    for i in range(len(titles)):\n        votes = [seed_scores[j][i] for j in range(use) if keys[i] != keys[j]]\n        best.append(max(votes) if votes else float("-inf"))\n    return sorted(range(len(titles)), key=lambda i: (-best[i], i))\n\n\ndef linked_articles(titles, texts, link_from=1, min_chars=2):\n    """Article keys of candidates whose title surface appears in the text of the top `link_from` chunks.\n\n    titles / texts: candidates in rerank order. A chunk does not link to its own article. Longer\n    surfaces are matched first and their spans hidden, so a short title that occurs only inside a\n    longer matched title does not count. Ordered by the best rerank position of the article.\n    """\n    keys = [article_key(t) for t in titles]\n    first = {}\n    for i, key in enumerate(keys):\n        first.setdefault(key, i)\n    surfaces = {}\n    for key, i in first.items():\n        s = title_surface(titles[i])\n        if len(s) >= min_chars:\n            surfaces.setdefault(s, set()).add(key)\n    found = set()\n    for src in range(min(link_from, len(titles))):\n        body = norm_text(texts[src])\n        for s in sorted(surfaces, key=len, reverse=True):   # longest first; a match hides its span\n            if s in body:\n                found |= {k for k in surfaces[s] if k != keys[src]}\n                body = body.replace(s, "\\0")\n    return sorted(found, key=lambda k: first[k])\n\n\ndef select_hop_indices(question, titles, texts, policy, hop2_scores=None):\n    """Positions of the chosen candidates, in rerank order.\n\n    hop2_scores: per seed position j, the second-stage scores of all candidates (needed when policy\n    hop2 > 0; at least hop2_seeds lists, fewer only when there are fewer candidates).\n    """\n    p = check_hop_policy(policy)\n    k, cap = min(p["k"], len(titles)), p["max_per_article"]\n    keys = [article_key(t) for t in titles]\n    chosen, count = [], {}\n\n    def take(i):\n        chosen.append(i)\n        count[keys[i]] = count.get(keys[i], 0) + 1\n\n    def new_article(i):\n        return len(chosen) < k and i not in chosen and keys[i] not in count\n\n    if p["title_boost"]:\n        for key in boosted_articles(question, titles, p["max_boost"]):\n            if len(chosen) < k:\n                take(keys.index(key))\n    if titles and 0 not in chosen and len(chosen) < k and (p["link"] or p["hop2"]):\n        take(0)                                  # the first hop: best chunk of the question itself\n    if p["link"]:\n        added = 0\n        for key in linked_articles(titles, texts, p["link_from"], p["min_link_chars"]):\n            i = keys.index(key)\n            if added < p["link"] and new_article(i):\n                take(i)\n                added += 1\n    if p["hop2"]:\n        if hop2_scores is None or len(hop2_scores) < min(p["hop2_seeds"], len(titles)):\n            raise ValueError("policy hop2 > 0 needs second-stage scores for %d seeds" % p["hop2_seeds"])\n        added = 0\n        for i in hop2_order(titles, hop2_scores, p["hop2_seeds"]):\n            if added >= p["hop2"] or len(chosen) >= k:\n                break\n            if new_article(i):\n                take(i)\n                added += 1\n    for i in range(len(titles)):\n        if len(chosen) >= k:\n            break\n        if i not in chosen and not (cap is not None and count.get(keys[i], 0) >= cap):\n            take(i)\n    for i in range(len(titles)):                 # the cap left too few: fill with skipped chunks\n        if len(chosen) >= k:\n            break\n        if i not in chosen:\n            take(i)\n    return sorted(chosen)\n\n\ndef select_hop_contexts(question, ranked, policy, hop2_scores=None):\n    """ranked: dicts with \'title\' and \'text\' in rerank order. Returns the chosen dicts in rerank order."""\n    idx = select_hop_indices(question, [c["title"] for c in ranked], [c["text"] for c in ranked], policy, hop2_scores)\n    return [ranked[i] for i in idx]\n\n\ndef hop2_query(question, top, max_chars=None):\n    """query2 for the second stage: the question, then the top-1 chunk (title and text)."""\n    text = top["text"] if max_chars is None else top["text"][:max_chars]\n    return question + "\\n" + top["title"] + "\\n" + text\n\n\nSWEEP_POLICIES = [\n    {"k": 5},\n    {"k": 5, "max_per_article": 2, "title_boost": True},                                    # v7 (k5-c2-t1)\n    {"k": 5, "max_per_article": 2, "link": 1},\n    {"k": 5, "max_per_article": 2, "hop2": 1},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "link": 1},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "link": 2},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "link": 1, "link_from": 2},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "link": 1, "min_link_chars": 3},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "hop2": 1},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "hop2": 2},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "hop2": 1, "hop2_seeds": 2},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "hop2": 1, "hop2_seeds": 3},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "hop2": 2, "hop2_seeds": 3},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "link": 1, "hop2": 1},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "link": 1, "hop2": 1, "hop2_seeds": 3},\n]\nGEN_POLICIES = [\n    {"k": 5, "max_per_article": 2, "title_boost": True},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "link": 1},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "hop2": 1},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "hop2": 1, "hop2_seeds": 3},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "link": 1, "hop2": 1},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "link": 1, "hop2": 1, "hop2_seeds": 3},\n]\n', 'tools/hop_context.py', 'exec'), globals())

# [bridge] 2段目のリランクは使わない。前半の比較は上位5件と v7 の選び方だけにして、時間を節約する
SWEEP_POLICIES = [{"k": 5}, {"k": 5, "max_per_article": 2, "title_boost": True}]
GEN_POLICIES = []

# %% [cell] pb3-05
# [hop model toggle] ここだけ変更する: 'base' | 'sft_v4' | 'sft'
def find_latest_v11_sft(sft_root="/content/drive/MyDrive/LLM講座最終コンペ_sft"):
    # rag_lora_sft_v11_bridge.ipynb が保存した、いちばん新しい v11 の merged_model を選ぶ
    import glob, json, os
    try:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
    except ImportError:
        pass
    found = []
    for path in sorted(glob.glob(os.path.join(sft_root, "*", "run_config.json"))):
        run_dir = os.path.dirname(path)
        try:
            with open(path, encoding="utf-8") as f:
                policy = (json.load(f).get("data") or {}).get("alignment_policy")
        except (OSError, ValueError):
            continue
        done = all(os.path.isfile(os.path.join(run_dir, "merged_model", n)) for n in ("config.json", "sft_provenance.json"))
        if policy == "v11_bridge_k8_gold_v1" and done:
            found.append(os.path.basename(run_dir))
    if not found:
        raise FileNotFoundError("v11 の SFT モデル（merged_model）が見つからない。rag_lora_sft_v11_bridge.ipynb を最後まで実行すること")
    print("v11 の SFT run:", found, "→ 使うのは", found[-1])
    return found[-1]


MODEL_CHOICE = 'sft'   # v11 を評価する（編集不要）
SFT_RUN_ID = find_latest_v11_sft()   # MODEL_CHOICE = 'sft' のときだけ使う。LLM講座最終コンペ_sft/<SFT_RUN_ID>/merged_model を評価する
import os, re
SFT_ROOT = '/content/drive/MyDrive/LLM講座最終コンペ_sft'
MODEL_SPECS = {
    "base": {
        "model": "Qwen/Qwen3.5-0.8B",
        "revision": "2fc06364715b967f1860aea9cf38778875588b17"
    },
    "sft_v4": {
        "model": "/content/drive/MyDrive/LLM講座最終コンペ_sft/2611111637/merged_model",
        "revision": None
    }
}
COVERED_RUN_IDS = {"base": "hop_base", "sft_v4": "hop_sft2611111637"}
if MODEL_CHOICE == 'sft':
    SFT_RUN_ID = str(SFT_RUN_ID).strip()
    if not SFT_RUN_ID:
        raise ValueError("MODEL_CHOICE = 'sft' のときは SFT_RUN_ID を設定すること（LLM講座最終コンペ_sft/ 直下のフォルダ名）")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", SFT_RUN_ID):
        raise ValueError("SFT_RUN_ID に使えるのは英数字・_・- だけ: %r" % SFT_RUN_ID)
    MODEL_SPECS['sft'] = {"model": SFT_ROOT + "/" + SFT_RUN_ID + "/merged_model", "revision": None}
    COVERED_RUN_IDS['sft'] = "hop_sft" + SFT_RUN_ID
elif MODEL_CHOICE in MODEL_SPECS:
    SFT_RUN_ID = '2611111637' if MODEL_CHOICE == 'sft_v4' else None
else:
    raise ValueError("MODEL_CHOICE は 'base'・'sft_v4'・'sft' のどれかにすること: %r" % MODEL_CHOICE)
if MODEL_CHOICE != 'base':
    try:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
    except ImportError:
        pass
    _model_dir = MODEL_SPECS[MODEL_CHOICE]["model"]
    if not os.path.isfile(os.path.join(_model_dir, "config.json")):
        raise FileNotFoundError("SFTモデル（merged_model）が見つからない: %s。SFT_RUN_ID と、SFT ノートブックの保存が終わっているかを確認すること" % _model_dir)
print("MODEL_CHOICE:", MODEL_CHOICE, "/ SFT_RUN_ID:", SFT_RUN_ID, "->", MODEL_SPECS[MODEL_CHOICE]["model"],
      "/ RUN_ID:", COVERED_RUN_IDS[MODEL_CHOICE])

# 配布DBの取得を速くする設定。huggingface_hub を読み込む前に設定する必要がある。
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

# [multihop policy] 編集不要。主の生成は上位5件（v6 と同じ入力）。比べる選び方は tools/hop_context.py の一覧
CONTEXT_POLICY = {"k": 5}
RUN_GENERATION_CHOICE = True
HOP2_MAX_LENGTH = 1024     # 2段目のリランクだけ、質問が長くなるので入力の上限を広げる（1段目は元の設定のまま）
HOP2_QUERY_CHARS = None    # 2段目の質問に入れる1位の資料の本文の文字数（None は全文）
NEED_HOP2 = needs_hop2(SWEEP_POLICIES + GEN_POLICIES)
HOP2_SEEDS = hop2_seed_count(SWEEP_POLICIES + GEN_POLICIES)   # 2段目で採点するシードの数（上位から）

# %% [cell] pb3-06
import google.colab
import re
VALIDATION_SIZE = 200
VALIDATION_SEED = 42
EVAL_SPLIT = 'tune'
RUN_GENERATION = RUN_GENERATION_CHOICE
EVAL_KS = [1, 5, 10, 50, 100]
# 初回は公式リポジトリのmainをcommitに解決して記録。比較時は記録されたSHAを指定。
JSQUAD_REVISION = '6f071c09316baae89c3d083a90985b4b1cb9968c'
# [step1.1 config]
# =====================================================================
# 1. 検索の組み合わせと実行名
# =====================================================================
# ここだけ変更すれば単体・任意の組み合わせで実行できる。
RETRIEVERS = ['ruri', 'bm25', 'qwen', 'bge']
# 例: ["qwen"] / ["ruri", "bge"] / ["bm25", "ruri", "bge", "qwen"]
from datetime import datetime
from zoneinfo import ZoneInfo
RUN_ID = 'pB3_ab_eval'

# =====================================================================
# 2. インデックス
# =====================================================================
BM25_INDEX = "bm25-sudachi-c"     # index/ 直下のフォルダ名
EMB_INDICES = {"ruri": "ruri-v3-310m", "bge": "bge-m3", "qwen": "qwen3-embedding-0.6b"}

# =====================================================================
# 3. モデル
# =====================================================================
# 質問の埋め込みに使う設定。デフォルト値は配布インデックスの index_config.json と同じ。
# 注意: model・revision・pooling・normalize・trust_remote_code は、文書ベクトルを作ったときと同じにすること。
#       違ってもエラーにはならず、検索精度だけが大きく下がる。
#       文書ベクトルを別の設定で作り直した場合は、EMB_INDICES をそのインデックスに変え、ここも合わせる。
#       query_prefix・max_length は質問側だけの設定なので、変えて試せる。
# index_config.json と食い違う項目は [step3.2 embedding] で表示する。
EMBED_CONFIGS = {'ruri': {'model': 'cl-nagoya/ruri-v3-310m', 'revision': '18b60fb8c2b9df296fb4212bb7d23ef94e579cd3', 'query_prefix': '検索クエリ: ', 'pooling': 'mean', 'normalize': True, 'max_length': 8192, 'trust_remote_code': False}, 'qwen': {'model': 'Qwen/Qwen3-Embedding-0.6B', 'revision': '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3', 'query_prefix': 'Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ', 'pooling': 'last', 'normalize': True, 'max_length': 8192, 'trust_remote_code': False}, 'bge': {'model': 'BAAI/bge-m3', 'revision': '5617a9f61b028005a4858fdac845db406aefb181', 'query_prefix': '', 'pooling': 'cls', 'normalize': True, 'max_length': 8192, 'trust_remote_code': False}}
EMBED_BATCH_SIZE = 1              # 質問埋め込みのバッチサイズ（T4の長い質問にも配慮）
DENSE_QUERY_BATCH_SIZE = 32       # 行列検索時にまとめて処理する質問数

# リランカーの設定。kind は計算方法: "cross_encoder"（Ruri・BGE）| "qwen3"（Qwen3-Reranker の yes / no 判定）
RERANKER_CONFIGS = {'ruri': {'model': 'cl-nagoya/ruri-v3-reranker-310m', 'revision': '2c23c61a90583f0348880a2ffb2d7fd29e2d14f1', 'kind': 'cross_encoder', 'max_length': 512, 'batch_size': 8}}
USE_RERANKER = False
RERANKER_NAME = 'ruri'

DEVICE = "auto"                   # 検索側のモデルの置き場所: "auto" | "cuda" | "cpu"

# =====================================================================
# 4. 検索と生成のパラメータ
# =====================================================================
FUSION = 'rrf'
BM25_K1 = 1.2
BM25_B = 0.75
BM25_TOP_K = 100                  # BM25 の候補数
RURI_TOP_K = 100                  # Ruri の候補数
BGE_TOP_K = 100                   # BGE-M3 の候補数
QWEN_TOP_K = 100                  # Qwen の候補数
# 検索名ごとの候補数。独自の埋め込み検索を加えた場合は、ここにも同じ名前で候補数を加える
RETRIEVER_TOP_K = {'ruri': 100, 'bm25': 100, 'qwen': 100, 'bge': 100}
RRF_K = 60
FUSED_TOP_K = 200
RERANK_CANDIDATES = 200
CONTEXT_TOP_K = check_hop_policy(CONTEXT_POLICY)['k']   # [context policy] 件数は CONTEXT_POLICY で決める

# =====================================================================
# 5. データの取得元・結果の保存先と実行範囲
# =====================================================================
HF_REPO = "bumbuboon/llm-course-final-2026"   # データとインデックスを置いた Hugging Face のデータセット
HF_REVISION = 'e8041a0494e1583fac9eac42699df44619cf84a3'
LOCAL_DATA = "/content/rag_data"  # データとインデックスの取得先（Colab のローカルディスク）
DRIVE_ROOT = "/content/drive/MyDrive"
WORK_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_validation"       # 自分の作業フォルダ（Drive）

# =====================================================================
# ここから下は派生値。編集不要。
# =====================================================================
CHUNKS_DIR = LOCAL_DATA + "/data/chunks"
INDEX_ROOT = LOCAL_DATA + "/index"   # 配布済みインデックスの取得先
DENSE_NAMES = [name for name in RETRIEVERS if name != "bm25"]
RUN_DIR = WORK_DIR + "/" + RUN_ID
if USE_RERANKER and RERANKER_NAME not in RERANKER_CONFIGS:
    raise ValueError("RERANKER_NAME の %r の設定が RERANKER_CONFIGS にない" % RERANKER_NAME)
RERANKER = RERANKER_CONFIGS[RERANKER_NAME] if USE_RERANKER else None

# RETRIEVERS の確認: 空・重複は禁止。埋め込み検索は、同じ名前の設定が3つの辞書にそろっている必要がある
if not RETRIEVERS:
    raise ValueError("RETRIEVERS が空である。使う検索を1つ以上指定すること")
_duplicates = sorted({name for name in RETRIEVERS if RETRIEVERS.count(name) > 1})
if _duplicates:
    raise ValueError("RETRIEVERS に同じ名前が重複している: %s" % _duplicates)
for name in RETRIEVERS:
    _tables = {"RETRIEVER_TOP_K": RETRIEVER_TOP_K} if name == "bm25" else {
        "EMB_INDICES": EMB_INDICES, "EMBED_CONFIGS": EMBED_CONFIGS, "RETRIEVER_TOP_K": RETRIEVER_TOP_K}
    _missing = [table for table, values in _tables.items() if name not in values]
    if _missing:
        raise ValueError("RETRIEVERS の %r の設定が %s にない。同じ名前で設定を加えること"
                         % (name, "・".join(_missing)))


print("RUN_ID     :", RUN_ID, "->", RUN_DIR)
print("RETRIEVERS :", RETRIEVERS, "/ FUSION:", FUSION if len(RETRIEVERS) > 1 else "なし")
print("TOP_K      :", {name: RETRIEVER_TOP_K[name] for name in RETRIEVERS})
print("BM25_INDEX :", BM25_INDEX if "bm25" in RETRIEVERS else "使わない")
print("EMB_INDICES:", {name: EMB_INDICES[name] for name in DENSE_NAMES})
print("RERANKER   :", "%s（%s）" % (RERANKER_NAME, RERANKER["model"]) if USE_RERANKER else "使わない")

if not re.fullmatch(r"[A-Za-z0-9_-]+", RUN_ID):
    raise ValueError("RUN_IDは英数字・_・-のみ")
if EVAL_SPLIT not in {"tune", "holdout"} or VALIDATION_SIZE <= 0:
    raise ValueError("検証設定が不正")
if not EVAL_KS or any(type(k) is not int or k <= 0 for k in EVAL_KS):
    raise ValueError("EVAL_KSは正の整数のリスト")
if max(EVAL_KS) > FUSED_TOP_K or any(RETRIEVER_TOP_K[n] < max(EVAL_KS) for n in RETRIEVERS):
    raise ValueError("各検索のTOP_KとFUSED_TOP_Kをmax(EVAL_KS)以上にしてください")
if CONTEXT_TOP_K <= 0 or CONTEXT_TOP_K > FUSED_TOP_K:
    raise ValueError("CONTEXT_TOP_Kが範囲外")
if USE_RERANKER and not CONTEXT_TOP_K <= RERANK_CANDIDATES <= FUSED_TOP_K:
    raise ValueError("CONTEXT_TOP_K <= RERANK_CANDIDATES <= FUSED_TOP_Kが必要")

# %% [cell] pb3-07
# [step1.2 env-check]
# ライブラリの版と GPU を確認する。想定と違う場合は警告を出す（結果は retrieval_config.json に記録する）
import importlib.metadata as _md
import platform
import torch

EXPECTED_VERSIONS = {"torch": "2.11.0", "vllm": "0.26.0"}

ENV = {"python": platform.python_version()}
for _pkg in ("torch", "transformers", "vllm", "sudachipy"):
    try:
        ENV[_pkg] = _md.version(_pkg)
    except _md.PackageNotFoundError:
        ENV[_pkg] = None
ENV["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
for _k, _v in ENV.items():
    print("  %-13s %s" % (_k, _v))
for _pkg, _want in EXPECTED_VERSIONS.items():
    if not (ENV.get(_pkg) or "").startswith(_want):
        print("[警告] %s の版が想定（%s）と違う: %s。ランタイムのバージョン 2026.07 を選び、[step0.1 setup-install] からやり直すこと"
              % (_pkg, _want, ENV.get(_pkg)))
if not ENV["gpu"]:
    print("[警告] GPU が使えない。ランタイムのタイプで T4 GPU を選ぶこと")

# %% [cell] pb3-08
# [covered319 env-guard] tune200 の 2611081427_01・_03 と同じ実行環境か確認する
EXPECTED_ENV = {"python": "3.12.13", "torch": "2.11.0+cu128", "transformers": "5.13.1", "vllm": "0.26.0+cu129"}
ALLOW_ENV_MISMATCH = False   # ランタイム2026.07を選べない場合だけTrueにし、差分を記録して報告する
_env_mismatch = {k: {"expected": v, "actual": ENV.get(k)} for k, v in EXPECTED_ENV.items() if ENV.get(k) != v}
if _env_mismatch:
    print("[環境差分]", _env_mismatch)
    if not ALLOW_ENV_MISMATCH:
        raise RuntimeError("実行環境が2611081427_01・_03と違う。ランタイムのバージョン2026.07を選び、Step 0からやり直すこと")
print("[env-guard] OK")

# %% [cell] pb3-09
# [step1.3 storage]
# 1) 配布済みデータと選択した検索インデックスをReadトークンで取得する
# 2) Drive をマウントし、作業フォルダ（実行結果の保存先）を作る
import json, os, time
from huggingface_hub import snapshot_download


def write_json(path, value):
    # 一時ファイルに書いてから置き換える（途中で止まっても壊れたファイルを残さない）
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def get_secret(name):
    try:
        from google.colab import userdata
        return userdata.get(name)
    except ImportError:
        value = os.environ.get(name)   # Colab 以外の環境
    except Exception:
        value = None
    if value is None:
        raise RuntimeError("Colab のシークレットに %s がない。左の鍵アイコンから追加し、"
                           "「ノートブックからのアクセス」を有効にすること" % name)
    return value


HF_READ_TOKEN = get_secret("HF_TOKEN")
os.environ["HF_TOKEN"] = HF_READ_TOKEN   # モデルの取得にも使う（トークンなしだと遅く、警告も出る）
# 選択した検索のインデックスのフォルダ名
SELECTED_INDEXES = ([BM25_INDEX] if "bm25" in RETRIEVERS else []) + [EMB_INDICES[name] for name in DENSE_NAMES]

# [covered319 db-cache] 配布DBを Drive にキャッシュする。HF_REVISION（固定）と同じ revision・同じファイルだけを使う。
# Drive の完全なキャッシュがあれば /content にコピーして HF からは取得しない。なければ HF から取得し、Drive に保存する。
import fnmatch, shutil
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfApi
import huggingface_hub.constants as _hf_constants
_hf_constants.HF_XET_HIGH_PERFORMANCE = True
try:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
except ImportError:
    pass

DB_PATTERNS = ["data/chunks/chunks-*.jsonl", "data/ATTRIBUTION.jsonl", "data/LICENSE.md", "index/chunk_offsets.npy"] + ["index/%s/*" % folder for folder in SELECTED_INDEXES]
DB_CACHE_ROOT = DRIVE_ROOT + "/LLM講座最終コンペ_cache/hf_datasets"
DB_MARKER = "_COMPLETE.json"
_info = HfApi().dataset_info(HF_REPO, revision=HF_REVISION, token=HF_READ_TOKEN, files_metadata=True)
HF_REVISION = _info.sha
DB_FILES = {s.rfilename: s.size for s in _info.siblings
            if any(fnmatch.fnmatch(s.rfilename, p) for p in DB_PATTERNS)}
if not DB_FILES or any(v is None for v in DB_FILES.values()):
    raise RuntimeError("配布DBのファイル一覧・サイズを取得できなかった")
DB_CACHE = "%s/%s@%s" % (DB_CACHE_ROOT, HF_REPO.replace("/", "__"), HF_REVISION)
DB_BYTES = sum(DB_FILES.values())
_gib = lambda n: n / 1024 ** 3
print("[db-cache] %s@%s: %d ファイル / %.2f GiB" % (HF_REPO, HF_REVISION[:12], len(DB_FILES), _gib(DB_BYTES)))
print("[db-cache] Drive に必要な空き容量（初回のみ）: %.2f GiB / ローカルの空き: %.1f GiB"
      % (_gib(DB_BYTES), _gib(shutil.disk_usage("/content" if os.path.isdir("/content") else "/").free)))
print("[db-cache] キャッシュ先:", DB_CACHE)


def _size_ok(path, size):
    return os.path.isfile(path) and os.path.getsize(path) == size


def _cached_files():
    marker = os.path.join(DB_CACHE, DB_MARKER)
    if not os.path.isfile(marker):
        return {}
    with open(marker, encoding="utf-8") as f:
        saved = json.load(f)
    if saved.get("repo") != HF_REPO or saved.get("revision") != HF_REVISION:
        return {}
    return saved["files"]


def _copy(src, dst, size):
    if _size_ok(dst, size):
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst + ".part")
    if os.path.getsize(dst + ".part") != size:
        raise RuntimeError("コピーしたファイルのサイズが違う: " + src)
    os.replace(dst + ".part", dst)


def _copy_all(names, src_root, dst_root, workers):
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda n: _copy(os.path.join(src_root, n), os.path.join(dst_root, n), DB_FILES[n]), names))


t0 = time.time()
_saved = _cached_files()
_hit = all(_saved.get(n) == s and _size_ok(os.path.join(DB_CACHE, n), s) for n, s in DB_FILES.items())
if _hit:
    print("[db-cache] Drive のキャッシュを使う（HF からは取得しない）")
    _copy_all(sorted(DB_FILES), DB_CACHE, LOCAL_DATA, workers=8)
else:
    print("[db-cache] キャッシュがない、または足りないので HF から取得する（途中で止まったら、このセルを再実行すると続きから取得する）")
    for _attempt in range(3):
        try:
            snapshot_download(repo_id=HF_REPO, repo_type="dataset", revision=HF_REVISION, local_dir=LOCAL_DATA,
                              allow_patterns=DB_PATTERNS, token=HF_READ_TOKEN, max_workers=16)
            break
        except Exception as _e:
            if _attempt == 2:
                raise
            print("[db-cache] 取得に失敗したので再試行する（%d/3）: %r" % (_attempt + 2, _e))
    _bad = [n for n, s in DB_FILES.items() if not _size_ok(os.path.join(LOCAL_DATA, n), s)]
    if _bad:
        raise RuntimeError("取得したファイルのサイズが一覧と違う: %s" % _bad[:5])
    print("[db-cache] Drive に保存する（%.2f GiB）" % _gib(DB_BYTES))
    _copy_all(sorted(DB_FILES), LOCAL_DATA, DB_CACHE, workers=4)
    write_json(os.path.join(DB_CACHE, DB_MARKER),
               {"repo": HF_REPO, "revision": HF_REVISION, "files": {**_saved, **DB_FILES}})
_bad = [n for n, s in DB_FILES.items() if not _size_ok(os.path.join(LOCAL_DATA, n), s)]
if _bad:
    raise RuntimeError("ローカルの配布DBが一覧と違う: %s" % _bad[:5])
print("[storage] 取得した（%.0f s、%s）" % (time.time() - t0, "Drive キャッシュ" if _hit else "HF"))


try:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
except ImportError:
    print("[storage] Colab 以外の環境である。DRIVE_ROOT 以下をそのまま使う")
os.makedirs(WORK_DIR, exist_ok=True)


def reserve_run_directory(work_dir, requested_id):
    # 同じ分の再実行でも既存結果を上書きしないよう、空きフォルダを確保する。
    suffix = 0
    while True:
        candidate = requested_id if suffix == 0 else "%s_%02d" % (requested_id, suffix)
        path = os.path.join(work_dir, candidate)
        try:
            os.makedirs(path, exist_ok=False)
            return candidate, path
        except FileExistsError:
            suffix += 1


RUN_ID, RUN_DIR = reserve_run_directory(WORK_DIR, RUN_ID)
print("保存先確定:", RUN_ID, "->", RUN_DIR)

# 選択したインデックスがそろっていて、作成が完了しているか確認する
INDEX_CONFIGS = {}
for folder in SELECTED_INDEXES:
    cfg_path = os.path.join(INDEX_ROOT, folder, "index_config.json")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError("index/%s/index_config.json がない。BM25_INDEX・EMB_INDICES を確認すること" % folder)
    with open(cfg_path) as f:
        INDEX_CONFIGS[folder] = json.load(f)
    if INDEX_CONFIGS[folder].get("status") != "complete":
        raise RuntimeError("index/%s は作成が完了していない（status=%s）" % (folder, INDEX_CONFIGS[folder].get("status")))
    print("[storage] index/%s: type=%s status=complete" % (folder, INDEX_CONFIGS[folder].get("type")))

# %% [markdown]
# ## 2. JSQuADの固定サンプルを作る
# 取得元: [公式JGLUE](https://github.com/yahoojapan/JGLUE) の
# `datasets/jsquad-v1.3/train-v1.3.json` のみ（CC BY-SA 4.0）。
# 記事タイトルのSHA-256でtune/holdoutを分離し、IDのハッシュ順で固定件数を抽出します。
# サンプル選択に検索結果・正解の有無は使いません。チューニングにはtuneを使用し、
# 設定を固めた後だけholdoutを実行してください。原文のcontextは取得後もモデル入力に使いません。

# %% [cell] pb3-11
import hashlib
import urllib.request
import subprocess
from pathlib import Path
from collections import Counter, defaultdict
import unicodedata

def normalize(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())

def normalize_title(title):
    return normalize(title.replace("_", " "))

def title_split(title):
    digest = hashlib.sha256(normalize_title(title).encode()).hexdigest()
    return "holdout" if int(digest, 16) % 5 == 0 else "tune"

def select_examples(payload, split, size, seed):
    rows = []
    seen = set()
    for article in payload["data"]:
        if title_split(article["title"]) != split:
            continue
        for paragraph in article["paragraphs"]:
            for qa in paragraph["qas"]:
                qid = str(qa["id"])
                if qid in seen:
                    raise ValueError("JSQuADのID重複")
                seen.add(qid)
                answers = list(dict.fromkeys(a["text"] for a in qa["answers"] if normalize(a["text"])))
                if not answers:
                    raise ValueError("正解が空の行があります")
                rows.append({"q_id": qid, "question": qa["question"],
                             "title": article["title"], "answers": answers})
    rows.sort(key=lambda q: (hashlib.sha256((str(seed) + ":" + q["q_id"]).encode()).hexdigest(), q["q_id"]))
    if len(rows) < size:
        raise ValueError("指定件数がsplitの件数を超えています")
    return rows[:size]

# %% [cell] pb3-12
if JSQUAD_REVISION == "main":
    JSQUAD_REVISION = subprocess.check_output(
        ["git", "ls-remote", "https://github.com/yahoojapan/JGLUE.git", "refs/heads/main"],
        text=True, timeout=60).split()[0]
if not re.fullmatch(r"[0-9a-f]{40}", JSQUAD_REVISION):
    raise ValueError("JSQUAD_REVISIONにはmainまたは40桁のcommit SHAを指定")
JSQUAD_URL = ("https://raw.githubusercontent.com/yahoojapan/JGLUE/" + JSQUAD_REVISION
              + "/datasets/jsquad-v1.3/train-v1.3.json")
with urllib.request.urlopen(JSQUAD_URL, timeout=120) as response:
    jsquad_bytes = response.read()
DATASET_SHA256 = hashlib.sha256(jsquad_bytes).hexdigest()
TARGET_QUESTIONS = select_examples(json.loads(jsquad_bytes), EVAL_SPLIT, VALIDATION_SIZE, VALIDATION_SEED)
del jsquad_bytes
SAMPLE_SHA256 = hashlib.sha256(json.dumps(TARGET_QUESTIONS, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
write_json(os.path.join(RUN_DIR, "validation_sample.json"), TARGET_QUESTIONS)
write_json(os.path.join(RUN_DIR, "dataset_manifest.json"), {
    "dataset": "JSQuAD v1.3 train", "source_url": JSQUAD_URL, "revision": JSQUAD_REVISION,
    "license": "CC BY-SA 4.0", "dataset_sha256": DATASET_SHA256,
    "sample_sha256": SAMPLE_SHA256, "size": len(TARGET_QUESTIONS),
    "seed": VALIDATION_SEED, "split": EVAL_SPLIT, "corpus_revision": HF_REVISION,
    "split_rule": "sha256(normalized title) modulo 5: 0=holdout, else=tune",
    "sampling_rule": "sha256(seed + ':' + q_id) ascending",
})
print("検証セット:", EVAL_SPLIT, len(TARGET_QUESTIONS), "問 / SHA256:", SAMPLE_SHA256)

# %% [cell] pb3-13
import numpy as np
CHUNK_FILES = sorted(f for f in os.listdir(CHUNKS_DIR) if f.startswith("chunks-") and f.endswith(".jsonl"))


OFFSETS_PATH = os.path.join(INDEX_ROOT, "chunk_offsets.npy")
CHUNK_OFFSETS = np.load(OFFSETS_PATH)
N_CHUNKS = len(CHUNK_OFFSETS)
_handles = {}


def get_chunks(chunk_ids):
    out = []
    for cid in chunk_ids:
        file_no, offset, length = CHUNK_OFFSETS[int(cid)]
        name = CHUNK_FILES[int(file_no)]
        if name not in _handles:
            _handles[name] = open(os.path.join(CHUNKS_DIR, name), "rb")
        fh = _handles[name]
        fh.seek(int(offset))
        out.append(json.loads(fh.read(int(length))))
    return out


print("配布チャンク:", N_CHUNKS, "/ ファイル数:", len(CHUNK_FILES))

# %% [cell] pb3-14
# [hop module] tools/colab_hop_eval.py をそのまま埋め込んだもの（編集不要）
_HOP_SOURCE = '"""Multi-article proxy eval set from JEMHopQA and its metrics. Run in Google Colab only (rule 6.2).\n\nThe official questions need several Wikipedia articles; JSQuAD-based sets (tune200, covered319)\nonly test single-article questions. This module\n\n  * builds a fixed eval set `hop_v1` from JEMHopQA corpus_ver1.2 (allowed dataset #6):\n    questions whose derivation subjects all have an article in the distributed corpus,\n  * measures whether the articles a question needs reach the final contexts, and\n  * scores answers by question type.\n\nEverything is mechanical (string / title matching, fixed hashes). It never reads the official\nquestions and prints counts only. Per-question files stay on Drive.\n\nDerivation = [subject, relation, [objects]]. "Article present" = a chunk whose title equals the\nsubject (NFKC, casefold, no spaces; a trailing parenthesis in the chunk title is also ignored).\n"Supported" = such a chunk also contains one of the objects as a string. Both are proxies: the\ntitle match can miss renamed articles and the string match can hit by chance.\n"""\nimport hashlib\nimport json\nimport re\nimport unicodedata\nimport urllib.request\nfrom collections import Counter, defaultdict\nfrom pathlib import Path\n\nJEMHOPQA_COMMIT = "fed5024f4f39f02727e699cb7ccb67935a779a5a"\nJEMHOPQA_FILES = {"dev": "corpus_ver1.2/dev_ver1.2.json", "train": "corpus_ver1.2/train_ver1.2.json"}\nHOP_EVAL_NAME = "hop_v1"\nHOLDOUT_MOD = 5\nFUSED_KS = (5, 10, 50, 100, 200)\nTRAILING_PAREN = re.compile(r"\\s*[（(][^（()）]*[)）]\\s*$")\nYES_NO = {"yes": "yes", "はい": "yes", "no": "no", "いいえ": "no"}\n\n\ndef hop_norm(text):\n    return "".join(unicodedata.normalize("NFKC", text or "").casefold().split())\n\n\ndef hop_title(title):\n    return hop_norm((title or "").replace("_", " "))\n\n\ndef title_keys(title):\n    """Keys a chunk title answers to: the full title and the title without a trailing parenthesis."""\n    return {hop_title(title), hop_title(TRAILING_PAREN.sub("", title or ""))} - {""}\n\n\ndef hop_hash(text):\n    return hashlib.sha256(text.encode()).hexdigest()\n\n\ndef holdout_entity(subject):\n    return int(hop_hash(hop_title(subject)), 16) % HOLDOUT_MOD == 0\n\n\ndef fetch_jemhopqa(name, commit=JEMHOPQA_COMMIT):\n    url = "https://raw.githubusercontent.com/aiishii/JEMHopQA/%s/%s" % (commit, JEMHOPQA_FILES[name])\n    with urllib.request.urlopen(url, timeout=120) as response:\n        data = response.read()\n    return json.loads(data), {"url": url, "sha256": hashlib.sha256(data).hexdigest()}\n\n\ndef hop_flatten(payload, source):\n    """Returns (rows, skipped reasons). Rows with an unexpected shape are skipped, not repaired."""\n    rows, skipped = [], Counter()\n    for item in payload:\n        derivations = []\n        for d in item.get("derivations") or []:\n            if not (isinstance(d, list) and len(d) == 3 and isinstance(d[0], str)):\n                derivations = None\n                break\n            objects = d[2] if isinstance(d[2], list) else [d[2]]\n            objects = [o for o in objects if isinstance(o, str) and hop_norm(o)]\n            if not hop_title(d[0]) or not objects:\n                derivations = None\n                break\n            derivations.append({"subject": d[0], "relation": d[1], "objects": objects})\n        if not derivations:\n            skipped["bad_derivations"] += 1\n        elif not (isinstance(item.get("question"), str) and isinstance(item.get("answer"), str)\n                  and hop_norm(item["question"]) and hop_norm(item["answer"]) and item.get("qid")):\n            skipped["bad_question_or_answer"] += 1\n        elif item.get("type") not in ("comparison", "compositional"):\n            skipped["unknown_type"] += 1\n        else:\n            rows.append({"q_id": str(item["qid"]), "question": item["question"], "answer": item["answer"],\n                         "type": item["type"], "derivations": derivations, "source": source,\n                         "time_dependent": bool(item.get("time_dependent"))})\n    return rows, dict(skipped)\n\n\ndef scan_corpus(rows, chunk_paths):\n    """One pass over the chunks. Returns (present subject keys, supported (row index, derivation index))."""\n    by_key = defaultdict(list)\n    for i, r in enumerate(rows):\n        for j, d in enumerate(r["derivations"]):\n            by_key[hop_title(d["subject"])].append((i, j, [hop_norm(o) for o in d["objects"]]))\n    present, supported = set(), set()\n    for path in chunk_paths:\n        with open(path, encoding="utf-8") as stream:\n            for line in stream:\n                chunk = json.loads(line)\n                keys = [k for k in title_keys(chunk["title"]) if k in by_key]\n                if not keys:\n                    continue\n                text = hop_norm(chunk["text"])\n                for key in keys:\n                    present.add(key)\n                    for i, j, objects in by_key[key]:\n                        if (i, j) not in supported and any(o in text for o in objects):\n                            supported.add((i, j))\n    return present, supported\n\n\ndef select_hop_eval(dev_rows, train_rows, present, supported):\n    """dev_rows + train_rows must be in the order passed to scan_corpus (dev first).\n\n    Eval = every eligible dev question + eligible train questions with a holdout subject.\n    Eligible = not time-dependent, every derivation subject has an article in the corpus,\n    question text not seen before. Order: sha256(q_id).\n    """\n    rows = dev_rows + train_rows\n    reasons, eligible, seen = {"dev": Counter(), "train": Counter()}, [], set()\n    order = sorted(range(len(rows)), key=lambda i: (rows[i]["source"] != "dev", hop_hash(rows[i]["q_id"]), rows[i]["q_id"]))\n    for i in order:\n        r = rows[i]\n        why = reasons[r["source"]]\n        question = hop_norm(r["question"])\n        if r["time_dependent"]:\n            why["time_dependent"] += 1\n        elif not all(hop_title(d["subject"]) in present for d in r["derivations"]):\n            why["article_missing"] += 1\n        elif question in seen:\n            why["duplicate_question"] += 1\n        elif r["source"] == "train" and not any(holdout_entity(d["subject"]) for d in r["derivations"]):\n            why["train_kept_for_teacher"] += 1\n        else:\n            seen.add(question)\n            strict = all((i, j) in supported for j in range(len(r["derivations"])))\n            eligible.append({"q_id": r["q_id"], "question": r["question"], "title": r["derivations"][0]["subject"],\n                             "answers": [r["answer"]], "type": r["type"], "derivations": r["derivations"],\n                             "source": r["source"], "strict": strict})\n    return eligible, {k: dict(v) for k, v in reasons.items()}\n\n\ndef _count(rows, key):\n    return dict(sorted(Counter(str(r[key]) for r in rows).items()))\n\n\ndef build_hop_eval(chunks_dir, chunk_files, out_root, corpus_revision, commit=JEMHOPQA_COMMIT):\n    out = Path(out_root) / HOP_EVAL_NAME\n    if (out / "hop_eval.json").exists():\n        raise FileExistsError("Eval set already exists; use a new version name: %s" % out)\n    dev_payload, dev_meta = fetch_jemhopqa("dev", commit)\n    train_payload, train_meta = fetch_jemhopqa("train", commit)\n    dev_rows, dev_skipped = hop_flatten(dev_payload, "dev")\n    train_rows, train_skipped = hop_flatten(train_payload, "train")\n    present, supported = scan_corpus(dev_rows + train_rows, [str(Path(chunks_dir) / f) for f in chunk_files])\n    rows, reasons = select_hop_eval(dev_rows, train_rows, present, supported)\n    if not rows:\n        raise ValueError("No JEMHopQA question has all its articles in the corpus")\n    titles = sorted({hop_title(d["subject"]) for r in rows for d in r["derivations"]})\n    manifest = {\n        "name": HOP_EVAL_NAME, "dataset": "JEMHopQA corpus_ver1.2", "source": "dev+train_holdout_subjects",\n        "license": "CC BY-SA 4.0", "commit": commit, "files": {"dev": dev_meta, "train": train_meta},\n        "corpus_revision": corpus_revision, "chunk_files": len(chunk_files),\n        "sample_sha256": hop_hash(json.dumps(rows, ensure_ascii=False, sort_keys=True)),\n        "rule": ("every derivation subject has a same-title chunk; not time_dependent; all eligible dev + "\n                 "eligible train with a subject where sha256(title) %% %d == 0; order sha256(q_id)" % HOLDOUT_MOD),\n        "size": len(rows), "by_source": _count(rows, "source"), "by_type": _count(rows, "type"),\n        "strict": sum(r["strict"] for r in rows),\n        "by_type_strict": _count([r for r in rows if r["strict"]], "type"),\n        "yes_no": sum(hop_norm(r["answers"][0]) in YES_NO for r in rows),\n        "subject_titles": len(titles),\n        "loaded": {"dev": len(dev_rows), "train": len(train_rows)},\n        "skipped_on_load": {"dev": dev_skipped, "train": train_skipped},\n        "not_selected": reasons,\n    }\n    out.mkdir(parents=True, exist_ok=True)\n    (out / "hop_eval.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\\n", encoding="utf-8")\n    (out / "eval_subject_titles.json").write_text(json.dumps(titles, ensure_ascii=False, indent=1) + "\\n", encoding="utf-8")\n    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")\n    return rows, manifest\n\n\ndef load_hop_eval(eval_dir):\n    eval_dir = Path(eval_dir)\n    rows = json.loads((eval_dir / "hop_eval.json").read_text(encoding="utf-8"))\n    manifest = json.loads((eval_dir / "manifest.json").read_text(encoding="utf-8"))\n    if hop_hash(json.dumps(rows, ensure_ascii=False, sort_keys=True)) != manifest["sample_sha256"] \\\n            or len(rows) != manifest["size"]:\n        raise ValueError("hop_eval.json does not match manifest.json")\n    return rows, manifest\n\n\ndef build_or_load_hop_eval(chunks_dir, chunk_files, out_root, corpus_revision):\n    """Builds hop_v1 on the first run and loads it afterwards. Returns (rows, manifest, built)."""\n    built = not (Path(out_root) / HOP_EVAL_NAME / "hop_eval.json").exists()\n    if built:\n        build_hop_eval(chunks_dir, chunk_files, out_root, corpus_revision)\n    rows, manifest = load_hop_eval(Path(out_root) / HOP_EVAL_NAME)\n    if manifest["corpus_revision"] != corpus_revision:\n        raise ValueError("hop_v1 was built against another corpus revision: %s" % manifest["corpus_revision"])\n    return rows, manifest, built\n\n\ndef manifest_summary(manifest):\n    return {k: v for k, v in manifest.items() if k != "files"}\n\n\n# ---------------------------------------------------------------- metrics\n\ndef _derivation_hits(question, chunks):\n    """Per derivation: (article among the chunks, supporting chunk among the chunks)."""\n    keyed = [(title_keys(c["title"]), hop_norm(c["text"])) for c in chunks]\n    hits = []\n    for d in question["derivations"]:\n        key, objects = hop_title(d["subject"]), [hop_norm(o) for o in d["objects"]]\n        same = [text for keys, text in keyed if key in keys]\n        hits.append((bool(same), any(o in text for text in same for o in objects)))\n    return hits\n\n\ndef hop_retrieval_rows(questions, retrieval_rows, get_chunks, fused_ks=FUSED_KS):\n    """questions / retrieval_rows are aligned lists. Rows hold flags and counts only, no text."""\n    out = []\n    for q, ret in zip(questions, retrieval_rows):\n        if q["q_id"] != ret["q_id"]:\n            raise ValueError("questions and retrieval rows are not aligned")\n        contexts = get_chunks(ret["context_ids"])\n        hits = _derivation_hits(q, contexts)\n        gold = [hop_norm(a) for a in q["answers"]]\n        row = {"q_id": q["q_id"], "type": q["type"], "strict": q["strict"], "source": q["source"],\n               "yes_no": gold[0] in YES_NO, "n_derivations": len(hits), "n_contexts": len(contexts),\n               "articles_hit": sum(t for t, _ in hits), "articles_all": all(t for t, _ in hits),\n               "articles_any": any(t for t, _ in hits),\n               "support_hit": sum(s for _, s in hits), "support_all": all(s for _, s in hits),\n               "distinct_articles": len({hop_title(c["title"]) for c in contexts}),\n               "answer_in_context": any(g in hop_norm(c["text"]) for c in contexts for g in gold)}\n        fused = get_chunks(ret["fused_ids"][:max(fused_ks)])\n        for k in fused_ks:\n            row["fused_articles_all@%d" % k] = all(t for t, _ in _derivation_hits(q, fused[:k]))\n        out.append(row)\n    return out\n\n\ndef _rate(rows, key):\n    return round(sum(bool(r[key]) for r in rows) / len(rows), 4) if rows else None\n\n\ndef _groups(rows):\n    groups = {"all": rows, "comparison": [r for r in rows if r["type"] == "comparison"],\n              "compositional": [r for r in rows if r["type"] == "compositional"],\n              "strict": [r for r in rows if r["strict"]], "dev": [r for r in rows if r["source"] == "dev"]}\n    return {k: v for k, v in groups.items() if v}\n\n\ndef summarize_hop_retrieval(rows, fused_ks=FUSED_KS):\n    out = {}\n    for name, group in _groups(rows).items():\n        out[name] = {"n": len(group), "articles_all": _rate(group, "articles_all"),\n                     "articles_any": _rate(group, "articles_any"), "support_all": _rate(group, "support_all"),\n                     "answer_in_context": _rate(group, "answer_in_context"),\n                     "mean_distinct_articles": round(sum(r["distinct_articles"] for r in group) / len(group), 3),\n                     **{"fused_articles_all@%d" % k: _rate(group, "fused_articles_all@%d" % k) for k in fused_ks}}\n    return out\n\n\ndef hop_char_f1(pred, gold):\n    p, g = hop_norm(pred), hop_norm(gold)\n    if not p or not g:\n        return float(p == g)\n    overlap = sum((Counter(p) & Counter(g)).values())\n    return 2 * overlap / (len(p) + len(g))\n\n\ndef hop_generation_rows(questions, predictions, hop_rows):\n    """predictions: {q_id: {\'answer\',\'chunk\'}}. em_yes_no also accepts はい/いいえ for YES/NO."""\n    out = []\n    for q, h in zip(questions, hop_rows):\n        pred = predictions[q["q_id"]]\n        answer = pred.get("answer") if isinstance(pred.get("answer"), str) else ""\n        p, golds = hop_norm(answer), [hop_norm(a) for a in q["answers"]]\n        em = bool(p) and p in golds\n        loose = em or (p in YES_NO and any(YES_NO.get(g) == YES_NO[p] for g in golds))\n        out.append({"q_id": q["q_id"], "type": q["type"], "strict": q["strict"], "source": q["source"],\n                    "yes_no": h["yes_no"], "articles_all": h["articles_all"], "em": em, "em_yes_no": loose,\n                    "char_f1": max(hop_char_f1(answer, a) for a in q["answers"]),\n                    "no_answer": not p, "null_chunk": pred.get("chunk") is None,\n                    "pred_is_yes_no": p in YES_NO})\n    return out\n\n\ndef summarize_hop_generation(rows):\n    def block(group):\n        return {"n": len(group), "em": _rate(group, "em"), "em_yes_no": _rate(group, "em_yes_no"),\n                "char_f1": round(sum(r["char_f1"] for r in group) / len(group), 4),\n                "no_answer": sum(r["no_answer"] for r in group), "null_chunk": sum(r["null_chunk"] for r in group),\n                "pred_is_yes_no": sum(r["pred_is_yes_no"] for r in group)}\n    groups = _groups(rows)\n    groups.update({"yes_no": [r for r in rows if r["yes_no"]], "not_yes_no": [r for r in rows if not r["yes_no"]],\n                   "articles_all": [r for r in rows if r["articles_all"]],\n                   "articles_missing": [r for r in rows if not r["articles_all"]]})\n    return {name: block(group) for name, group in groups.items() if group}\n'
exec(compile(_HOP_SOURCE, 'tools/colab_hop_eval.py', 'exec'), globals())

# %% [cell] pb3-15
# [hop switch] 評価する問題を hop_v1（JEMHopQA）に差し替える。初回は作成して Drive に保存する
HOP_ROOT = DRIVE_ROOT + "/LLM講座最終コンペ_validation/eval_sets"
os.makedirs(HOP_ROOT, exist_ok=True)
TARGET_QUESTIONS, HOP_MANIFEST, _hop_built = build_or_load_hop_eval(CHUNKS_DIR, CHUNK_FILES, HOP_ROOT, HF_REVISION)
COVERED_MANIFEST = HOP_MANIFEST
EVAL_SPLIT = HOP_MANIFEST["name"]
SAMPLE_SHA256 = HOP_MANIFEST["sample_sha256"]
write_json(os.path.join(RUN_DIR, "validation_sample.json"), TARGET_QUESTIONS)
write_json(os.path.join(RUN_DIR, "dataset_manifest.json"), manifest_summary(HOP_MANIFEST))
write_json(os.path.join(RUN_DIR, "run_manifest.json"),
           {"run_id": RUN_ID, "eval_set": EVAL_SPLIT, "sample_sha256": SAMPLE_SHA256, "model_choice": MODEL_CHOICE,
            "sft_run_id": SFT_RUN_ID, "generator": MODEL_SPECS[MODEL_CHOICE], "environment": ENV,
            "note": "multi-article proxy eval (JEMHopQA); not the official score"})
print("評価セット:", EVAL_SPLIT, len(TARGET_QUESTIONS), "問 / SHA256:", SAMPLE_SHA256, "/ 今回作成:", _hop_built)
print("HOP_EVAL_BEGIN")
print(json.dumps(manifest_summary(HOP_MANIFEST), ensure_ascii=False, indent=1))
print("HOP_EVAL_END")

# %% [cell] pb3-16
def answer_hit(contexts, answers, title=None):
    gold = [normalize(a) for a in answers if normalize(a)]
    return any((title is None or normalize_title(c["title"]) == normalize_title(title))
               and any(a in normalize(c["text"]) for a in gold) for c in contexts)

def char_f1(prediction, gold):
    p, g = normalize(prediction), normalize(gold)
    if not p or not g:
        return float(p == g)
    overlap = sum((Counter(p) & Counter(g)).values())
    return 2 * overlap / (len(p) + len(g))

def answer_scores(prediction, answers):
    prediction = prediction if isinstance(prediction, str) else ""
    return {"raw_em": float(prediction in answers),
            "normalized_em": float(any(normalize(prediction) == normalize(a) for a in answers)),
            "char_f1": max((char_f1(prediction, a) for a in answers), default=0.0)}

def summarize(rows, keys):
    return {"n": len(rows), **{k: sum(r[k] for r in rows) / len(rows) if rows else None for k in keys}}

# %% [markdown]
# ## 3. 配布コーパスとの照合
# 全チャンクを1回走査します。検索性能とは独立した照合で、生成入力や検索順位には影響しません。

# %% [cell] pb3-18
# [hop coverage] hop_v1 は、根拠の記事がすべてコーパスにある問題だけでできている（作成時に全チャンクを走査済み）
coverage = {q["q_id"]: {"title_present": True, "answer_present": True} for q in TARGET_QUESTIONS}
write_json(os.path.join(RUN_DIR, "corpus_coverage.json"), coverage)
print("根拠の記事がすべてコーパスにある問題:", len(coverage), "/ うち根拠の値の文字列も記事内にある:",
      sum(q["strict"] for q in TARGET_QUESTIONS))


# [pB3 load_both] hop_v1 (117問) に加えて covered319_v1 (319問) もまとめて1段目検索する
HOP_QUESTIONS = list(TARGET_QUESTIONS)
_C319_PATH = os.path.join(DRIVE_ROOT, "LLM講座最終コンペ_validation", "eval_sets", "covered319_v1", "covered_eval.json")
with open(_C319_PATH, encoding="utf-8") as _cf:
    _c319_raw = json.load(_cf)
C319_QUESTIONS = [dict(r, q_id="c319:" + str(r["q_id"])) for r in _c319_raw]
TARGET_QUESTIONS = HOP_QUESTIONS + C319_QUESTIONS
print("[pB3] loaded hop_v1=%d + covered319=%d = total %d questions" % (len(HOP_QUESTIONS), len(C319_QUESTIONS), len(TARGET_QUESTIONS)))

# %% [markdown]
# ## 4. 検索・統合・リランク
# 配布ベースラインの実装を使用します。必要なモデルを順に解放します。

# %% [cell] pb3-20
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


bm25 = None
if "bm25" in RETRIEVERS:
    t0 = time.time()
    bm25 = BM25(os.path.join(INDEX_ROOT, BM25_INDEX))
    print("[bm25] %s: %dチャンク / %d語（%.0f s）" % (BM25_INDEX, bm25.n, len(bm25.vocab), time.time() - t0))
else:
    print("[bm25] 使わない（RETRIEVERS に bm25 がない）")

# %% [cell] pb3-21
# [step3.2 embedding]
import gc


def pick_device():
    if DEVICE != "auto":
        return DEVICE
    return "cuda" if torch.cuda.is_available() else "cpu"


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Encoder:
    def __init__(self, spec):
        from transformers import AutoModel, AutoTokenizer
        self.spec, self.prefix, self.device = spec, spec["query_prefix"], pick_device()
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        kw = dict(revision=spec["revision"], trust_remote_code=spec["trust_remote_code"])
        self.tokenizer = AutoTokenizer.from_pretrained(spec["model"], **kw)
        self.tokenizer.padding_side = "right"  # CLS/mean/lastすべてで文書作成時の方式と揃える
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is None:
                raise ValueError("padding 用のトークンがない")
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModel.from_pretrained(spec["model"], dtype=dtype, attn_implementation="sdpa", **kw).to(self.device).eval()

    @torch.inference_mode()
    def encode(self, texts, batch_size=EMBED_BATCH_SIZE):
        out = []
        for i in range(0, len(texts), batch_size):
            batch = [self.prefix + t for t in texts[i:i + batch_size]]
            tok = self.tokenizer(batch, padding=True, truncation=True,
                                 max_length=self.spec["max_length"], return_tensors="pt").to(self.device)
            hidden = self.model(**tok).last_hidden_state
            mask = tok["attention_mask"]
            if self.spec["pooling"] == "mean":
                m = mask.unsqueeze(-1).to(hidden.dtype)
                vec = (hidden * m).sum(1) / m.sum(1).clamp_min(1)
            elif self.spec["pooling"] == "cls":
                vec = hidden[:, 0]
            else:   # "last"（Qwen）: 右詰めのpaddingなので、最後の有効トークンは有効トークン数 - 1 の位置
                last = mask.sum(1) - 1
                if (last < 0).any():
                    raise ValueError("有効トークンがない入力がある")
                vec = hidden[torch.arange(len(batch), device=hidden.device), last]
            vec = vec.float()
            if self.spec["normalize"]:
                vec = torch.nn.functional.normalize(vec, p=2, dim=1)
            out.append(vec.cpu().numpy())
        return np.concatenate(out)


QUERY_ONLY_KEYS = {"query_prefix", "max_length"}   # 文書ベクトルと揃えなくてよい項目

# 選択した全モデルについて、EMBED_CONFIGS とインデックス作成時の設定を照合する。実際のモデル読み込みは次の検索セル。
DENSE_INDEXES = {}
for name in DENSE_NAMES:
    folder = os.path.join(INDEX_ROOT, EMB_INDICES[name])
    spec, built = EMBED_CONFIGS[name], INDEX_CONFIGS[EMB_INDICES[name]]["embed"]   # [step1.3 storage] で読み込み済み
    if spec["pooling"] not in ("mean", "cls", "last"):
        raise ValueError('EMBED_CONFIGS["%s"]["pooling"] は "mean" | "cls" | "last" のいずれかにすること: %r'
                         % (name, spec["pooling"]))
    DENSE_INDEXES[name] = {"folder": folder, "embed": spec, "index_embed": built}
    print("[embedding]", name, folder, spec["model"], spec["pooling"])
    for key in spec:
        if spec[key] == built.get(key):
            continue
        if key in QUERY_ONLY_KEYS:
            print("  [変更] %s: 質問側の %s を変えている（インデックス %r / この実行 %r）" % (name, key, built.get(key), spec[key]))
        else:
            print("  [警告] %s: %s が文書ベクトル作成時と違う（インデックス %r / この実行 %r）。検索精度が大きく下がる"
                  % (name, key, built.get(key), spec[key]))

# %% [cell] pb3-22
# [step4.1 dense-search]
import re


def document_shards(folder):
    # 数字部分で並べるだけ。配列は検索時に各ファイルを1回ずつ読み込む。
    found = []
    for name in os.listdir(folder):
        match = re.fullmatch(r"emb_(\d+)\.npy", name)
        if match:
            found.append((int(match.group(1)), name))
    return [name for _, name in sorted(found)]


def search_dense_index(name, queries):
    # 検索モデルは1つずつ、文書ベクトルは1シャードずつ読み込む。
    if not queries:
        return {}
    entry = DENSE_INDEXES[name]
    folder, spec = entry["folder"], entry["embed"]
    files = document_shards(folder)
    device = pick_device()
    k = min(RETRIEVER_TOP_K[name], N_CHUNKS)
    encoder = q_gpu = block = sim = best_scores = best_ids = None
    try:
        encoder = Encoder(spec)
        q_array = encoder.encode(queries)
        # 質問ベクトルを作った後はモデルを解放し、文書検索のメモリを空ける。
        del encoder
        free_gpu()
        q_gpu = torch.from_numpy(q_array).to(device)
        best_scores = torch.full((len(queries), k), -torch.inf, device=device)
        best_ids = torch.full((len(queries), k), -1, device=device, dtype=torch.long)
        offset = 0
        for file in files:
            arr = np.load(os.path.join(folder, file), allow_pickle=False)
            block = torch.from_numpy(arr).to(device, dtype=torch.float32)
            for start in range(0, len(queries), DENSE_QUERY_BATCH_SIZE):
                stop = min(start + DENSE_QUERY_BATCH_SIZE, len(queries))
                sim = q_gpu[start:stop] @ block.T
                vals, ids = torch.topk(sim, min(k, len(arr)), dim=1)
                ids += offset
                candidates = torch.cat((best_scores[start:stop], vals), dim=1)
                candidate_ids = torch.cat((best_ids[start:stop], ids), dim=1)
                selected, order = torch.topk(candidates, k, dim=1)
                best_scores[start:stop] = selected
                best_ids[start:stop] = candidate_ids.gather(1, order)
                del sim, vals, ids, candidates, candidate_ids, selected, order
            offset += len(arr)
            del arr, block
        ids_list = best_ids.cpu().tolist()
        scores_list = best_scores.cpu().tolist()
        return {query: list(zip(ids_list[i], scores_list[i])) for i, query in enumerate(queries)}
    finally:
        encoder = q_gpu = block = sim = best_scores = best_ids = None
        free_gpu()


# 実行対象の質問だけ検索し、上位k件の結果を保持する。
# 同じ質問文は一度だけ処理する。
_query_texts = list(dict.fromkeys(q["question"] for q in TARGET_QUESTIONS))
DENSE_RESULTS = {}
for name in DENSE_NAMES:
    t0 = time.time()
    DENSE_RESULTS[name] = search_dense_index(name, _query_texts)
    print("[dense]", name, len(_query_texts), "問 / top %d / %.0f s" % (RETRIEVER_TOP_K[name], time.time() - t0))

# %% [cell] pb3-23
# [step4.2 reranker]
class Reranker:
    # Qwen3-Reranker の公式の書式。質問と文書を渡し、次の語が "yes" になる確率をスコアにする
    QWEN3_PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and "
                    'the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
    QWEN3_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, spec):
        from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
        self.spec, self.device = spec, pick_device()
        self.fp32 = self.device == "cpu"
        dtype = torch.float32 if self.fp32 else torch.float16
        if spec["kind"] == "qwen3":
            self.tokenizer = AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"], padding_side="left")
            self.model = AutoModelForCausalLM.from_pretrained(
                spec["model"], revision=spec["revision"], dtype=dtype).to(self.device).eval()
            self.no_yes = [self.tokenizer.convert_tokens_to_ids(t) for t in ("no", "yes")]
            self.prefix = self.tokenizer.encode(self.QWEN3_PREFIX, add_special_tokens=False)
            self.suffix = self.tokenizer.encode(self.QWEN3_SUFFIX, add_special_tokens=False)
        elif spec["kind"] == "cross_encoder":
            self.tokenizer = AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"])
            self.model = AutoModelForSequenceClassification.from_pretrained(
                spec["model"], revision=spec["revision"], dtype=dtype).to(self.device).eval()
        else:
            raise ValueError("RERANKER の kind が不明である: %r" % spec["kind"])

    def _tokenize(self, query, batch):
        if self.spec["kind"] == "qwen3":
            texts = ["<Instruct>: %s\n<Query>: %s\n<Document>: %s" % (self.spec["instruction"], query, p) for p in batch]
            enc = self.tokenizer(texts, padding=False, truncation="longest_first", return_attention_mask=False,
                                 max_length=self.spec["max_length"] - len(self.prefix) - len(self.suffix))
            enc["input_ids"] = [self.prefix + ids + self.suffix for ids in enc["input_ids"]]
            return self.tokenizer.pad(enc, padding=True, return_tensors="pt").to(self.device)
        return self.tokenizer([query] * len(batch), batch, padding=True, truncation=True,
                              max_length=self.spec["max_length"], return_tensors="pt").to(self.device)

    def _forward(self, tok):
        if self.spec["kind"] == "qwen3":
            # 最後の位置の "no" と "yes" の logits だけを使う（全位置の語彙 logits は計算しない）
            logits = self.model(**tok, logits_to_keep=1).logits[:, -1, self.no_yes].float()
            return logits, torch.softmax(logits, dim=1)[:, 1]
        logits = self.model(**tok).logits.float()
        return logits, logits[:, 0] if logits.shape[-1] == 1 else logits[:, -1]

    @torch.inference_mode()
    def score(self, query, passages):
        scores = []
        for i in range(0, len(passages), self.spec["batch_size"]):
            tok = self._tokenize(query, passages[i:i + self.spec["batch_size"]])
            logits, col = self._forward(tok)
            if not torch.isfinite(logits).all() and not self.fp32:
                # float16 で NaN / inf が出たときだけ float32 で計算し直す
                self.model.float()
                self.fp32 = True
                logits, col = self._forward(tok)
            scores.extend(col.cpu().tolist())
        return scores


reranker = Reranker(RERANKER) if USE_RERANKER else None
print("[reranker]", "%s（%s）" % (RERANKER_NAME, RERANKER["model"]) if USE_RERANKER else "使わない")

# %% [cell] pb3-24

# [multihop hop2] 2段目のリランク: 「質問＋1位の資料」で、同じ候補をもう一度採点する（編集不要）
def hop2_scores(query2, ranked):
    saved = reranker.spec
    reranker.spec = {**saved, "max_length": HOP2_MAX_LENGTH}
    try:
        return reranker.score(query2, [c["title"] + "\n" + c["text"] for c in ranked])
    finally:
        reranker.spec = saved

# %% [cell] pb3-25
# [step5.1 pipeline]

SEARCHERS = {}
if "bm25" in RETRIEVERS:
    SEARCHERS["bm25"] = lambda query: bm25.search(query)
for name in DENSE_NAMES:
    SEARCHERS[name] = DENSE_RESULTS[name].__getitem__


def rrf(results, k=RRF_K):
    # results: {検索名: [(chunk_id, スコア), ...]}。順位だけを使う
    scores = {}
    for ranked in results.values():
        for rank, (cid, _) in enumerate(ranked, 1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda cid: (-scores[cid], cid))


# 統合方法の一覧。FUSION で名前を指定する。戻り値は chunk_id のリスト（関連が高い順）
FUSIONS = {
    "rrf": rrf,
}


def fuse(results):
    if len(results) == 1:   # 検索が1つなら統合しない
        ranked = [cid for cid, _ in next(iter(results.values()))]
    else:
        ranked = FUSIONS[FUSION](results)
    return ranked[:FUSED_TOP_K]


def retrieve(query):
    # 検索側の出口は、最終順位順のchunk_id・title・textを持つdictのリスト。
    fused = fuse({name: SEARCHERS[name](query) for name in RETRIEVERS})
    candidate_ids = fused[:RERANK_CANDIDATES] if reranker is not None else fused[:CONTEXT_TOP_K]
    contexts = get_chunks(candidate_ids)
    if reranker is not None and contexts:
        scores = reranker.score(query, [c["title"] + "\n" + c["text"] for c in contexts])
        order = sorted(range(len(contexts)), key=lambda i: (-scores[i], contexts[i]["chunk_id"]))
        contexts = [contexts[i] for i in order[:CONTEXT_TOP_K]]
    return [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]} for c in contexts]

# %% [cell] pb3-26
# [pB3 eval_ab_and_merge] 案2マージ作成 ＋ 検索2通り(v19 vs v22) × 読み手4通り 横並び評価
import gc, glob, json, os, re, shutil, subprocess, sys, time, types, unicodedata
from collections import Counter
from pathlib import Path

_BR = {"__name__": "bridge_retrieval", "article_key": article_key, "norm_text": norm_text, "title_surface": title_surface}
exec(compile('"""Corpus-wide article expansion for multi-article questions (retrieval side only).\n\nhop_v1 showed that the answer string reaches the top-5 contexts for only 44% of the questions, and\nthat picking among the 200 reranked candidates (tools/hop_context.py) gathers the articles but often\nnot the chunk that holds the needed fact. This module reaches articles in the whole corpus instead:\n\n  qtitle  articles whose title appears in the question (comparison questions, first hop)\n  link    articles whose title appears in the top first-stage chunks (title links)\n  answer  the article named by a first answer of the reader (Iter-RetGen idea)\n  llm     the article named by the LLM when asked what to look up next (agentic search,\n          public Q&A #39 / #60: allowed in the retrieval stage)\n  oracle  (evaluation only) the articles of the gold derivations, to measure the ceiling\n\nEvery chunk of a reached article (up to a cap) is scored by the same reranker with the original\nquestion, so first-stage and expanded chunks are comparable; each article contributes its best\n`per_article` chunks. Contexts are passed to the LLM best score first.\n\nRules kept: chunks are read as they are (no edit, no split); the LLM output is used only to choose\nwhat to search, never put into the contexts. Pure Python, prints no text.\n"""\nimport json\nimport re\nimport unicodedata\n\ntry:   # local tests; in Colab these names are already globals (tools/context_selection.py is exec\'d first)\n    from tools.context_selection import article_key, norm_text, title_surface\nexcept ImportError:\n    pass\n\n_NUMERIC = re.compile(r"^[0-9０-９年月日世紀代\\-‐–—~〜.,%％]+$")\n_QUOTES = "「」『』\\"\'“”‘’()（）[]【】"\nBRIDGE_KEYS = ("qtitle", "link", "answer", "llm", "oracle")\nPOLICY_DEFAULT = {"k": 5, "first": 5, "qtitle": 0, "link": 0, "link_from": 2, "answer": 0, "llm": 0, "oracle": 0,\n                  "per_article": 1}\n\n\n# ---------------------------------------------------------------- article index\n\ndef build_article_index(pairs):\n    """pairs: iterable of (chunk_id, title).\n\n    Returns {"chunks": {article_key: sorted chunk ids}, "titles": {article_key: first title seen}}.\n    """\n    chunks, titles = {}, {}\n    for cid, title in pairs:\n        key = article_key(title)\n        chunks.setdefault(key, []).append(int(cid))\n        titles.setdefault(key, title)\n    for ids in chunks.values():\n        ids.sort()\n    return {"chunks": chunks, "titles": titles}\n\n\ndef subject_article(subject, index, matcher):\n    """Article key of a JEMHopQA derivation subject (evaluation only): exact title, else the surface."""\n    key = article_key((subject or "").replace("_", " "))\n    if key in index["chunks"]:\n        return key\n    found = matcher.resolve(subject)\n    return found[0] if found else None\n\n\ndef iter_chunk_titles(paths):\n    """(chunk_id, title) for every line of the chunk files, in file order."""\n    for path in paths:\n        with open(path, encoding="utf-8") as stream:\n            for line in stream:\n                chunk = json.loads(line)\n                yield chunk["chunk_id"], chunk["title"]\n\n\nclass TitleMatcher:\n    """Finds corpus article titles inside a text: longest surface first, a match hides its span.\n\n    titles: {article_key: original title} (one representative title per article). Surfaces shorter\n    than min_chars or made only of digits/date characters are ignored (years are articles too, but\n    they link almost every chunk).\n    """\n\n    def __init__(self, titles, min_chars=2, max_chars=40):\n        self.surfaces = {}\n        for key, title in titles.items():\n            s = title_surface(title)\n            if min_chars <= len(s) <= max_chars and not _NUMERIC.match(s):\n                self.surfaces.setdefault(s, set()).add(key)\n        self.lengths = sorted({len(s) for s in self.surfaces}, reverse=True)\n\n    def find(self, text, limit=None, exclude=()):\n        """Article keys named in text, longest surface first (ties: first position)."""\n        body = norm_text(text)\n        hits = []\n        for n in self.lengths:\n            i = 0\n            while i + n <= len(body):\n                s = body[i:i + n]\n                if "\\0" not in s and s in self.surfaces:\n                    hits.append((n, i, s))\n                    body = body[:i] + "\\0" * n + body[i + n:]\n                    i += n\n                else:\n                    i += 1\n        out = []\n        for _, _, s in sorted(hits, key=lambda h: (-h[0], h[1])):\n            for key in sorted(self.surfaces[s]):\n                if key not in out and key not in exclude:\n                    out.append(key)\n        return out[:limit] if limit is not None else out\n\n    def resolve(self, text, limit=1):\n        """Article keys for a short name (an LLM answer): the exact surface, else names inside it."""\n        s = title_surface(text)\n        if s in self.surfaces:\n            return sorted(self.surfaces[s])[:limit]\n        return self.find(text, limit=limit)\n\n\n# ---------------------------------------------------------------- the LLM bridge\n\ndef bridge_prompt(question, contexts, max_chars=400):\n    """Fixed instruction + retrieved chunks + question only (no examples: public Q&A #43)."""\n    docs = "\\n\\n".join("%s\\n%s" % (c["title"], c["text"][:max_chars]) for c in contexts)\n    return ("次の資料と質問を読んでください。質問に答えるために、次に調べるべき Wikipedia の記事の名前を1つだけ書いてください。"\n            "質問の答えそのものではなく、答えを探すために調べる人物・作品・場所・組織・出来事などの名前を書きます。"\n            "記事の名前だけを出力してください。\\n\\n資料:\\n" + docs + "\\n\\n質問: " + question)\n\n\ndef parse_bridge(raw, max_chars=40):\n    """The name in an LLM output: the JSON \'answer\' if it is JSON, else the first line without quotes."""\n    text = (raw or "").strip()\n    try:\n        payload = json.loads(text)\n        if isinstance(payload, dict) and isinstance(payload.get("answer"), str):\n            text = payload["answer"]\n    except (json.JSONDecodeError, TypeError):\n        pass\n    line = next((l for l in text.splitlines() if l.strip()), "")\n    line = unicodedata.normalize("NFKC", line).strip().strip(_QUOTES).strip()\n    line = re.sub(r"^(記事名|記事|答え|回答)\\s*[:：]\\s*", "", line).strip().strip(_QUOTES).strip()\n    return line[:max_chars]\n\n\n# ---------------------------------------------------------------- policies\n\ndef check_policy(policy):\n    p = {**POLICY_DEFAULT, **(policy or {})}\n    unknown = set(p) - set(POLICY_DEFAULT)\n    if unknown:\n        raise ValueError("unknown policy keys: %s" % sorted(unknown))\n    for key, value in p.items():\n        if type(value) is not int or value < (1 if key in ("k", "link_from", "per_article") else 0):\n            raise ValueError("policy %s must be a non-negative int (k, link_from, per_article >= 1)" % key)\n    if p["first"] > p["k"]:\n        raise ValueError("policy first must be <= k")\n    return p\n\n\ndef policy_tag(policy):\n    p = check_policy(policy)\n    tag = "k%d-f%d" % (p["k"], p["first"])\n    for key, short in (("qtitle", "q"), ("link", "l"), ("answer", "a"), ("llm", "m"), ("oracle", "o")):\n        if p[key]:\n            tag += "-%s%d" % (short, p[key])\n    if p["link"] and p["link_from"] != 2:\n        tag += "f%d" % p["link_from"]\n    if p["per_article"] != 1:\n        tag += "-p%d" % p["per_article"]\n    return tag\n\n\ndef needed_articles(policy, keys_by_kind):\n    """Article keys to expand for a policy, in priority order (kind order of BRIDGE_KEYS)."""\n    p = check_policy(policy)\n    out = []\n    for kind in BRIDGE_KEYS:\n        for key in keys_by_kind.get(kind, [])[:p[kind]]:\n            if key not in out:\n                out.append(key)\n    return out\n\n\ndef assemble(first, expanded, policy, keys_by_kind):\n    """Pick the contexts.\n\n    first:    first-stage chunks in rerank order, dicts with chunk_id, title, text, score.\n    expanded: {article_key: chunks of that article with score, any order}.\n    Order of picking: the top `first` first-stage chunks; then, per article in priority order\n    (needed_articles), its best `per_article` chunks not chosen yet; then the next first-stage chunks\n    until k. Returned best score first (ties: chunk_id).\n    """\n    p = check_policy(policy)\n    chosen, seen = [], set()\n\n    def take(c):\n        if len(chosen) < p["k"] and c["chunk_id"] not in seen:\n            chosen.append(c)\n            seen.add(c["chunk_id"])\n\n    for c in first[:p["first"]]:\n        take(c)\n    for key in needed_articles(p, keys_by_kind):\n        ranked = sorted(expanded.get(key, []), key=lambda c: (-c["score"], c["chunk_id"]))\n        added = 0\n        for c in ranked:\n            if added >= p["per_article"] or len(chosen) >= p["k"]:\n                break\n            if c["chunk_id"] not in seen:\n                take(c)\n                added += 1\n    for c in first[p["first"]:]:\n        take(c)\n    return sorted(chosen, key=lambda c: (-c["score"], c["chunk_id"]))\n\n\nSWEEP_POLICIES = [\n    {"k": 5, "first": 5},\n    {"k": 8, "first": 8},\n    {"k": 8, "first": 5, "qtitle": 3},\n    {"k": 8, "first": 4, "qtitle": 2, "link": 2},\n    {"k": 8, "first": 4, "qtitle": 2, "link": 4, "link_from": 3},\n    {"k": 8, "first": 4, "qtitle": 2, "answer": 2},\n    {"k": 8, "first": 4, "qtitle": 2, "llm": 2},\n    {"k": 8, "first": 4, "qtitle": 2, "answer": 1, "llm": 1},\n    {"k": 10, "first": 4, "qtitle": 2, "link": 2, "answer": 1, "llm": 1},\n    {"k": 10, "first": 4, "qtitle": 2, "link": 2, "answer": 1, "llm": 1, "per_article": 2},\n    {"k": 8, "first": 4, "oracle": 3},\n    {"k": 10, "first": 4, "oracle": 3, "per_article": 2},\n]\nGEN_POLICIES = [\n    {"k": 8, "first": 8},\n    {"k": 8, "first": 5, "qtitle": 3},\n    {"k": 8, "first": 4, "qtitle": 2, "link": 2},\n    {"k": 8, "first": 4, "qtitle": 2, "answer": 1, "llm": 1},\n    {"k": 10, "first": 4, "qtitle": 2, "link": 2, "answer": 1, "llm": 1},\n    {"k": 8, "first": 4, "oracle": 3},\n]\n', "tools/bridge_retrieval.py", "exec"), _BR)
bridge = types.SimpleNamespace(**_BR)
_BL = {"__name__": "bridge_link"}
exec(compile('"""Finding the second article of a chained question by following title links, then re-scoring (retrieval side only).\n\nv12 showed that the paragraph picked inside a reached article is mostly right (the fact chunk ranks first\nfor 80% of the measurable derivations); what fails for compositional questions is reaching the second\narticle at all (all articles present for 0.57 of them). The v11 keys rarely name it: the LLM\'s next\narticle is the gold one for 0.11 of the compositional questions, the first answer for 0.08.\n\nThe second article is usually named in the chunk of the first article that states the first relation\n(e.g. "the director of film A is B"). Here the candidates are the article titles found in\n  * the best chunk (original-question rerank) of each question-title article, and\n  * the top first-stage chunks,\nand each candidate article is ranked by the best reranker score of its first chunks for the original\nquestion ("follow the links, then re-score"). The old "link" key took the candidates in surface-length\norder without re-scoring.\n\nPure Python, prints no text. Chunk text is never edited; only article choice changes.\n"""\n\nLINK_CAND_MAX = 12      # candidate articles per question\nLINK_PER_SOURCE = 8     # titles taken from one source chunk\nRANK_CAP = 20           # first chunks of a candidate article scored to rank it\nFIRST_SOURCES = 3       # top first-stage chunks used as link sources\n\nVARIANTS = (\n    {"name": "cur", "policy": {"k": 8, "first": 4, "qtitle": 2, "answer": 1, "llm": 1}, "link": "none"},   # v11 official\n    {"name": "oldlink_l2", "policy": {"k": 8, "first": 4, "qtitle": 2, "link": 2}, "link": "old"},\n    {"name": "relink_l2", "policy": {"k": 8, "first": 4, "qtitle": 2, "link": 2}, "link": "relink"},\n    {"name": "relink_l1a1", "policy": {"k": 8, "first": 4, "qtitle": 2, "link": 1, "answer": 1}, "link": "relink"},\n    {"name": "relink_l1m1", "policy": {"k": 8, "first": 4, "qtitle": 2, "link": 1, "llm": 1}, "link": "relink"},\n    {"name": "relink_f3l1a1m1", "policy": {"k": 8, "first": 3, "qtitle": 2, "link": 1, "answer": 1, "llm": 1},\n     "link": "relink"},\n)\n\n\ndef link_candidates(sources, matcher, key_of, exclude=(), limit=LINK_CAND_MAX, per_source=LINK_PER_SOURCE):\n    """Article keys named in the source chunks, in source order (a chunk never links to its own article)."""\n    out, skip = [], set(exclude)\n    for c in sources:\n        for key in matcher.find(c["text"], limit=per_source, exclude=skip | {key_of(c["title"])}):\n            if key not in out:\n                out.append(key)\n                if len(out) >= limit:\n                    return out\n    return out\n\n\ndef rank_candidates(cands, best_scores):\n    """Candidates by their best chunk score (higher first); ties keep the discovery order."""\n    pos = {c: i for i, c in enumerate(cands)}\n    return sorted(cands, key=lambda c: (-best_scores.get(c, float("-inf")), pos[c]))\n\n\ndef link_keys(keys, policy_link, relink):\n    """keys_by_kind for bridge.assemble with the link slot taken from the chosen source."""\n    out = dict(keys)\n    out["link"] = {"none": [], "old": keys.get("link", []), "relink": relink}[policy_link]\n    return out\n\n\ndef best_rank(order, gold):\n    """1-based best rank of any gold key in order; None if absent."""\n    found = [i + 1 for i, k in enumerate(order) if k in gold]\n    return min(found) if found else None\n\n\ndef bucket(rank):\n    if rank is None:\n        return "none"\n    if rank <= 2:\n        return str(rank)\n    return "3-5" if rank <= 5 else ">5"\n\n\ndef summarize_links(rows):\n    """rows: per question {\'type\',\'extra_gold\',\'n_cands\',\'in_cands\',\'relink\',\'oldlink\',\'answer\',\'llm\'}.\n\n    extra_gold: the question has a gold article that is not a question-title article (the one to reach).\n    relink / oldlink: best rank of such an article in the ordering; answer / llm: the key names one.\n    """\n    out = {}\n    groups = {"all": rows}\n    for r in rows:\n        groups.setdefault(r["type"], []).append(r)\n    for name, group in sorted(groups.items()):\n        need = [r for r in group if r["extra_gold"]]\n        s = {"n": len(group), "need_second": len(need),\n             "cands_mean": round(sum(r["n_cands"] for r in group) / len(group), 2) if group else None,\n             "in_cands": sum(r["in_cands"] for r in need), "answer_names_it": sum(r["answer"] for r in need),\n             "llm_names_it": sum(r["llm"] for r in need)}\n        for kind in ("relink", "oldlink"):\n            counts = {"1": 0, "2": 0, "3-5": 0, ">5": 0, "none": 0}\n            for r in need:\n                counts[bucket(r[kind])] += 1\n            s["rank_" + kind] = counts\n        out[name] = s\n    return out\n', "tools/bridge_link.py", "exec"), _BL)
blink = types.SimpleNamespace(**_BL)
_PARA = {"__name__": "para_select"}
exec(compile('"""Which paragraph of an expanded article to give the reader (retrieval side only).\n\nThe v11 bridge retrieval reaches the right articles (hop_v1: 0.85, 1.0 with the gold articles), but\nthe paragraph holding the needed fact is in the 8 contexts for only about half of the questions, even\nwith the gold articles. Each expanded article contributes its best chunk among its first 40, scored\nby the reranker with the original question. For a compositional question the text is mostly about the\nfirst entity, so inside the second article the fact paragraph may not win.\n\nVariants compared here (all keep the chunk text as is; LLM output is only a search query):\n  orig   reranker(original question)                       -- the v11 official selection\n  title  reranker(article title + " " + question)\n  sub    reranker(sub-query): the LLM writes what to look up in that article (query decomposition,\n         public Q&A rows 12/15/26/40; fixed instruction, no examples: rows 35/44)\n  rrf    reciprocal-rank fusion of orig and sub inside the article\n  cap    40 (current) or 200 first chunks of the article\n\nThe chosen chunk keeps its original-question score for the final ordering of the 8 contexts, so the\norder rule is the one v11 was trained with. Pure Python, prints no text.\n"""\nimport re\nimport unicodedata\n\nMAX_CAP = 200\nRRF_K = 60\nQUERY_KINDS = ("orig", "title", "sub")\nSELECTIONS = ("orig", "title", "sub", "rrf")\nVARIANTS = (\n    {"name": "orig_c40", "query": "orig", "cap": 40},     # v11 official\n    {"name": "orig_c200", "query": "orig", "cap": 200},\n    {"name": "title_c40", "query": "title", "cap": 40},\n    {"name": "sub_c40", "query": "sub", "cap": 40},\n    {"name": "rrf_c40", "query": "rrf", "cap": 40},\n    {"name": "sub_c200", "query": "sub", "cap": 200},\n    {"name": "rrf_c200", "query": "rrf", "cap": 200},\n)\n_QUOTES = "「」『』\\"\'“”‘’()（）[]【】"\n_PREFIX = re.compile(r"^(検索文|検索クエリ|クエリ|答え|回答)\\s*[:：]\\s*")\n\n\ndef subquery_prompt(question, title):\n    """Fixed instruction + article title + question (no examples)."""\n    return ("次の質問に答えるために、Wikipedia の記事「%s」の中から必要な段落を探します。"\n            "この記事で調べるべきことを、短い検索文で1つだけ書いてください。検索文だけを出力してください。"\n            "\\n\\n質問: %s" % (title, question))\n\n\ndef parse_subquery(raw, fallback, max_chars=80):\n    """First non-empty line without quotes or a label; the fallback (the question) if nothing is left."""\n    line = next((l for l in (raw or "").splitlines() if l.strip()), "")\n    line = unicodedata.normalize("NFKC", line).strip().strip(_QUOTES).strip()\n    line = _PREFIX.sub("", line).strip().strip(_QUOTES).strip()\n    return line[:max_chars] if line else fallback\n\n\ndef title_query(title, question):\n    return "%s %s" % (title, question)\n\n\ndef ranks(scores):\n    """1-based rank of each position (higher score first, ties by position)."""\n    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))\n    out = [0] * len(scores)\n    for r, i in enumerate(order, 1):\n        out[i] = r\n    return out\n\n\ndef selection_scores(scores, kind, k=RRF_K):\n    """Selection score per chunk for a selection kind; scores: {query kind: [score per chunk]}."""\n    if kind in QUERY_KINDS:\n        return list(scores[kind])\n    if kind == "rrf":\n        a, b = ranks(scores["orig"]), ranks(scores["sub"])\n        return [1.0 / (k + x) + 1.0 / (k + y) for x, y in zip(a, b)]\n    raise ValueError("unknown selection kind: %r" % kind)\n\n\ndef selection(chunks, scores, kind, cap=None):\n    """Expanded chunks for assemble_sel: score = original-question score (ordering), sel = selection score."""\n    n = len(chunks) if cap is None else min(cap, len(chunks))\n    head = {name: values[:n] for name, values in scores.items()}\n    sel = selection_scores(head, kind)\n    return [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"], "score": head["orig"][i], "sel": sel[i]}\n            for i, c in enumerate(chunks[:n])]\n\n\ndef assemble_sel(bridge, first, expanded, policy, keys_by_kind):\n    """bridge.assemble, except that each article\'s chunks are picked by \'sel\' (default: \'score\').\n\n    The returned contexts are ordered by \'score\' (the original-question reranker score), as in v11.\n    """\n    p = bridge.check_policy(policy)\n    chosen, seen = [], set()\n\n    def take(c):\n        if len(chosen) < p["k"] and c["chunk_id"] not in seen:\n            chosen.append(c)\n            seen.add(c["chunk_id"])\n\n    for c in first[:p["first"]]:\n        take(c)\n    for key in bridge.needed_articles(p, keys_by_kind):\n        ranked = sorted(expanded.get(key, []), key=lambda c: (-c.get("sel", c["score"]), c["chunk_id"]))\n        added = 0\n        for c in ranked:\n            if added >= p["per_article"] or len(chosen) >= p["k"]:\n                break\n            if c["chunk_id"] not in seen:\n                take(c)\n                added += 1\n    for c in first[p["first"]:]:\n        take(c)\n    return sorted(chosen, key=lambda c: (-c["score"], c["chunk_id"]))\n\n\n# ---------------------------------------------------------------- diagnosis (hop_v1, evaluation only)\n\ndef support_positions(objects, texts):\n    """Positions (in article order) of the chunk texts holding any of the objects; both normalized."""\n    objects = [o for o in objects if o]\n    return [i for i, t in enumerate(texts) if any(o in t for o in objects)]\n\n\ndef best_rank(sel, positions):\n    """Best 1-based rank among the support positions scored (inside len(sel)); None if none was scored."""\n    scored = [p for p in positions if p < len(sel)]\n    if not scored:\n        return None\n    r = ranks(sel)\n    return min(r[p] for p in scored)\n\n\ndef bucket(rank):\n    if rank is None:\n        return "none"\n    if rank == 1:\n        return "1"\n    if rank <= 3:\n        return "2-3"\n    if rank <= 10:\n        return "4-10"\n    return ">10"\n\n\ndef summarize_diag(rows):\n    """rows: per derivation {\'type\',\'hop\',\'resolved\',\'n_chunks\',\'support_any\',\'support_in40\',\'support_in200\',\'rank\'}."""\n    out = {}\n    groups = {}\n    for r in rows:\n        for name in ("all", "%s_hop%d" % (r["type"], r["hop"] + 1)):\n            groups.setdefault(name, []).append(r)\n    for name, group in sorted(groups.items()):\n        ok = [r for r in group if r["resolved"]]\n        s = {"n": len(group), "resolved": len(ok), "support_any": sum(r["support_any"] for r in ok),\n             "support_in40": sum(r["support_in40"] for r in ok), "support_in200": sum(r["support_in200"] for r in ok),\n             "chunks_gt40": sum(r["n_chunks"] > 40 for r in ok), "chunks_gt200": sum(r["n_chunks"] > 200 for r in ok)}\n        for kind in SELECTIONS:\n            counts = {"1": 0, "2-3": 0, "4-10": 0, ">10": 0, "none": 0}\n            for r in ok:\n                counts[bucket(r["rank"][kind])] += 1\n            s["rank_" + kind] = counts\n        out[name] = s\n    return out\n', "tools/para_select.py", "exec"), _PARA)
para = types.SimpleNamespace(**_PARA)
_TIDF = {"__name__": "title_idf", "article_key": article_key, "norm_text": norm_text, "title_surface": title_surface}
exec(compile('"""IDF-weighted title matching and section_heading formatting for retrieval & reranking (Pillar A1 + A2).\n\nProblems addressed in v14:\n  1. TitleMatcher (tools/bridge_retrieval.py) has no document-frequency (DF) filter and ranks\n     matches strictly by surface length. High-DF generic Wikipedia titles (e.g. long common\n     nouns or country/media names) fill the 12-candidate link cap and push out specific 2-5 char\n     proper nouns (people, places, works).\n  2. Distributed chunks include `section_heading`, which v14 drops when scoring with the reranker\n     (`title + "\\\\n" + text`). Including `section_heading` in the reranker scoring text improves\n     paragraph selection without touching `generation_inputs` (chunk text stays completely intact).\n\nAll operations are deterministic, mechanical, and use only the distributed corpus chunks.\nPure Python, prints nothing.\n"""\nimport math\nimport re\nfrom collections import Counter\n\ntry:\n    from tools.context_selection import article_key, norm_text, title_surface\nexcept ImportError:\n    pass\n\n_NUMERIC = re.compile(r"^[0-9０-９年月日世紀代\\-‐–—~〜.,%％]+$")\n_SENT_SPLIT = re.compile(r"[。！？\\n]+")\n_CONTENT_RUN = re.compile(r"[一-龥ァ-ヴーa-z0-9]{2,}")\n\nDF_VERSION = "title_df_v1"\nDEFAULT_MAX_DF_RATIO = 0.005     # >0.5% of sampled chunks -> generic stop title for link expansion\nDEFAULT_SAMPLE_STRIDE = 20       # every 20th chunk (~50k of 1M chunks) -> fast & accurate DF estimate\nSAME_SENT_BONUS = 1.5            # boost for link candidate in a sentence overlapping question content\n\n\ndef rerank_text(chunk):\n    """Text passed to the reranker only: adds section_heading if present. Never edits chunk[\'text\']."""\n    heading = (chunk.get("section_heading") or "").strip()\n    title = chunk.get("title") or ""\n    head = ("%s - %s" % (title, heading)) if heading else title\n    return "%s\\n%s" % (head, chunk.get("text") or "")\n\n\ndef _build_surface_tables(titles, min_chars=2, max_chars=40):\n    """Returns (surfaces: {surface: set(article_keys)}, prefix2: {2-char prefix: sorted lengths desc})."""\n    surfaces = {}\n    for key, title in titles.items():\n        s = title_surface(title)\n        if min_chars <= len(s) <= max_chars and not _NUMERIC.match(s):\n            surfaces.setdefault(s, set()).add(key)\n    prefix2_lens = {}\n    for s in surfaces:\n        prefix2_lens.setdefault(s[:2], set()).add(len(s))\n    prefix2 = {p: sorted(lens, reverse=True) for p, lens in prefix2_lens.items()}\n    return surfaces, prefix2\n\n\ndef _scan_non_overlapping(body, surfaces, prefix2):\n    """Fast longest-match-first scan using 2-char prefix index. Returns [(length, pos, surface)]."""\n    n_body = len(body)\n    if n_body < 2 or not prefix2:\n        return []\n    hits = []\n    used = bytearray(n_body)\n    # Collect candidate matches via prefix2, then resolve longest-first greedily\n    cands = []\n    for i in range(n_body - 1):\n        lens = prefix2.get(body[i:i + 2])\n        if not lens:\n            continue\n        for ln in lens:\n            if i + ln <= n_body:\n                s = body[i:i + ln]\n                if s in surfaces:\n                    cands.append((ln, i, s))\n                    break   # longest match starting at i\n    cands.sort(key=lambda h: (-h[0], h[1]))\n    for ln, i, s in cands:\n        if any(used[i:i + ln]):\n            continue\n        used[i:i + ln] = b"\\x01" * ln\n        hits.append((ln, i, s))\n    return hits\n\n\ndef compute_title_df(titles, chunk_iter, sample_stride=DEFAULT_SAMPLE_STRIDE, min_chars=2, max_chars=40):\n    """Counts in how many sampled chunks each title surface appears.\n\n    chunk_iter: iterable of (chunk_id, title, text) (or chunk dicts).\n    Returns {"version", "sample_stride", "n_sampled", "min_chars", "max_chars", "df": {surface: count}}.\n    """\n    surfaces, prefix2 = _build_surface_tables(titles, min_chars=min_chars, max_chars=max_chars)\n    df = Counter()\n    n_sampled = 0\n    for item in chunk_iter:\n        if isinstance(item, dict):\n            cid, text = int(item["chunk_id"]), item.get("text") or ""\n        else:\n            cid, _, text = item\n            cid = int(cid)\n        if sample_stride > 1 and (cid % sample_stride != 0):\n            continue\n        n_sampled += 1\n        body = norm_text(text)\n        seen_in_chunk = {s for _, _, s in _scan_non_overlapping(body, surfaces, prefix2)}\n        for s in seen_in_chunk:\n            df[s] += 1\n    return {\n        "version": DF_VERSION,\n        "sample_stride": int(sample_stride),\n        "n_sampled": int(n_sampled),\n        "min_chars": int(min_chars),\n        "max_chars": int(max_chars),\n        "df": dict(df),\n    }\n\n\ndef _question_terms(question):\n    """Content character runs (Kanji / Katakana / alnum >= 2 chars) from normalized question."""\n    q = norm_text(question)\n    if not q:\n        return set()\n    return set(_CONTENT_RUN.findall(q))\n\n\nclass IDFTitleMatcher:\n    """Drop-in upgrade to bridge_retrieval.TitleMatcher with DF stop filtering and IDF ranking."""\n\n    def __init__(self, titles, df_stats=None, min_chars=2, max_chars=40,\n                 max_df_ratio=DEFAULT_MAX_DF_RATIO, min_stop_df=5):\n        self.surfaces, self.prefix2 = _build_surface_tables(titles, min_chars=min_chars, max_chars=max_chars)\n        self.max_df_ratio = float(max_df_ratio)\n        self.min_stop_df = int(min_stop_df)\n        if df_stats and df_stats.get("n_sampled", 0) > 0:\n            self.n_sampled = int(df_stats["n_sampled"])\n            self.df = dict(df_stats.get("df") or {})\n        else:\n            self.n_sampled = 0\n            self.df = {}\n\n    def df_ratio(self, surface):\n        if self.n_sampled <= 0:\n            return 0.0\n        return self.df.get(surface, 0) / self.n_sampled\n\n    def is_stop(self, surface):\n        cnt = self.df.get(surface, 0)\n        return self.n_sampled > 0 and cnt >= self.min_stop_df and (cnt / self.n_sampled) > self.max_df_ratio\n\n    def idf(self, surface):\n        if self.n_sampled <= 0:\n            return 1.0\n        return math.log((self.n_sampled + 1.0) / (self.df.get(surface, 0) + 1.0))\n\n    def find_qtitle(self, text, limit=None, exclude=()):\n        """Article keys named in a question: non-stop first, then IDF-weighted score (specific proper nouns win)."""\n        body = norm_text(text)\n        hits = _scan_non_overlapping(body, self.surfaces, self.prefix2)\n        scored = []\n        for ln, pos, s in hits:\n            stop = self.is_stop(s)\n            score = self.idf(s) * (1.0 + 0.08 * min(ln, 12))\n            scored.append((stop, -score, -ln, pos, s))\n        scored.sort()\n        out = []\n        excl = set(exclude)\n        for _, _, _, _, s in scored:\n            for key in sorted(self.surfaces[s]):\n                if key not in out and key not in excl:\n                    out.append(key)\n        return out[:limit] if limit is not None else out\n\n    def find(self, text, limit=None, exclude=()):\n        """Default find: compatible with bridge_retrieval.TitleMatcher.find, using IDF prioritization."""\n        return self.find_qtitle(text, limit=limit, exclude=exclude)\n\n    def find_links(self, text, question="", limit=None, exclude=(), drop_stop=True,\n                   same_sent_bonus=SAME_SENT_BONUS):\n        """Article keys linked inside a chunk: drops high-DF generic titles, ranks by IDF + question-sentence overlap."""\n        q_terms = _question_terms(question)\n        sents = [s for s in _SENT_SPLIT.split(text or "") if s.strip()]\n        if not sents:\n            sents = [text or ""]\n        best_by_surface = {}   # surface -> (score, length, first_pos)\n        offset = 0\n        for sent in sents:\n            body = norm_text(sent)\n            overlap = bool(q_terms and any(t in body for t in q_terms))\n            bonus = same_sent_bonus if overlap else 0.0\n            for ln, pos, s in _scan_non_overlapping(body, self.surfaces, self.prefix2):\n                if drop_stop and self.is_stop(s):\n                    continue\n                sc = self.idf(s) + bonus\n                gpos = offset + pos\n                prev = best_by_surface.get(s)\n                if prev is None or (sc, ln, -gpos) > (prev[0], prev[1], -prev[2]):\n                    best_by_surface[s] = (sc, ln, gpos)\n            offset += len(body) + 1\n        ranked = sorted(best_by_surface.items(), key=lambda kv: (-kv[1][0], -kv[1][1], kv[1][2], kv[0]))\n        out = []\n        excl = set(exclude)\n        for s, _ in ranked:\n            for key in sorted(self.surfaces[s]):\n                if key not in out and key not in excl:\n                    out.append(key)\n        return out[:limit] if limit is not None else out\n\n    def resolve(self, text, limit=1):\n        """Exact title surface first (even if stop), else IDF-weighted find_qtitle."""\n        s = title_surface(text)\n        if s in self.surfaces:\n            return sorted(self.surfaces[s])[:limit]\n        return self.find_qtitle(text, limit=limit)\n\n\ndef idf_link_candidates(sources, matcher, key_of, question="", exclude=(), limit=12, per_source=8, drop_stop=True):\n    """Drop-in replacement for bridge_link.link_candidates using IDF filtering and sentence-overlap priority."""\n    out, skip = [], set(exclude)\n    for c in sources:\n        own = key_of(c["title"])\n        found = matcher.find_links(c["text"], question=question, limit=per_source,\n                                   exclude=skip | {own}, drop_stop=drop_stop)\n        for key in found:\n            if key not in out:\n                out.append(key)\n                if len(out) >= limit:\n                    return out\n    return out\n', "tools/title_idf.py", "exec"), _TIDF)
tidf = types.SimpleNamespace(**_TIDF)
_QP = {"__name__": "query_planner", "article_key": article_key, "norm_text": norm_text,
       "title_surface": title_surface, "rerank_text": tidf.rerank_text}
exec(compile('"""Search-stage Query-Planner 0.8B helpers (Pillar B).\n\nRule compliance (public Q&A #39, #43, #60, #61):\n  * Runs strictly in the retrieval stage (before Step 6.2), and releases VRAM completely before\n    Step 7.2 launches the answering LLM (never two LLMs loaded simultaneously).\n  * Fixed instruction + retrieved chunks + question only (zero few-shot examples: Q&A #43).\n  * Planner output is used ONLY to pick search queries / article candidates; it is NEVER placed\n    into `generation_inputs` chunk text.\n\nPure Python, prints nothing.\n"""\nimport json\nimport re\nimport unicodedata\n\ntry:\n    from tools.context_selection import article_key, norm_text, title_surface\n    from tools.title_idf import rerank_text\nexcept ImportError:\n    pass\n\nPLANNER_POLICY = "pillarB_query_planner_v1"\nPLANNER_SCHEMA = {\n    "type": "object",\n    "properties": {\n        "need_hop2": {"type": "boolean"},\n        "bridge_entity": {"type": "string"},\n        "hop2_query": {"type": "string"},\n    },\n    "required": ["need_hop2", "bridge_entity", "hop2_query"],\n    "additionalProperties": False,\n}\n_PAREN = re.compile(r"\\s*[（(][^（()）]*[)）]\\s*$")\n_QUOTES = "「」『』\\"\'“”‘’()（）[]【】"\n\n\ndef _raw_title(title):\n    return _PAREN.sub("", unicodedata.normalize("NFKC", title or "")).strip()\n\n\ndef planner_prompt(question, first_chunks, max_chars=450, max_chunks=4):\n    """Fixed instruction + top first-stage chunks + question (no examples: Q&A #43)."""\n    blocks = []\n    for idx, c in enumerate(first_chunks[:max_chunks], 1):\n        heading = (c.get("section_heading") or "").strip()\n        head = ("%s - %s" % (c["title"], heading)) if heading else c["title"]\n        blocks.append("[%d] %s\\n%s" % (idx, head, (c.get("text") or "")[:max_chars]))\n    docs = "\\n\\n".join(blocks)\n    return (\n        "次の質問と1段目の検索資料を読んでください。\\n"\n        "この質問に答えるために別の Wikipedia 記事を追加で検索する必要があるかを判定し、JSONだけを返してください。\\n"\n        "キーは need_hop2 (true または false)、bridge_entity (次に調べるべき記事名、不要なら空文字)、"\n        "hop2_query (追加検索用の短い単一質問文、不要なら空文字) の3つです。\\n"\n        \'形式: {"need_hop2":true,"bridge_entity":"記事名","hop2_query":"検索文"}\\n\\n\'\n        "資料:\\n" + docs + "\\n\\n質問: " + question\n    )\n\n\ndef parse_planner_output(raw, max_entity_chars=40, max_query_chars=120):\n    """Parses Query-Planner JSON output safely. Returns normalized dict."""\n    default = {"need_hop2": False, "bridge_entity": "", "hop2_query": ""}\n    if not isinstance(raw, str) or not raw.strip():\n        return default\n    try:\n        payload = json.loads(raw.strip())\n    except ValueError:\n        return default\n    if not isinstance(payload, dict):\n        return default\n    need = bool(payload.get("need_hop2", False))\n    ent = payload.get("bridge_entity") if isinstance(payload.get("bridge_entity"), str) else ""\n    qry = payload.get("hop2_query") if isinstance(payload.get("hop2_query"), str) else ""\n    ent = unicodedata.normalize("NFKC", ent).strip().strip(_QUOTES).strip()[:max_entity_chars]\n    qry = unicodedata.normalize("NFKC", qry).strip().strip(_QUOTES).strip()[:max_query_chars]\n    if not need or (not ent and not qry):\n        return default\n    if not qry and ent:\n        qry = ent\n    return {"need_hop2": True, "bridge_entity": ent, "hop2_query": qry}\n\n\ndef build_planner_target(row, first_chunks, article_titles=None):\n    """Mechanically builds Query-Planner supervision target from a pool_v2 row."""\n    src = row.get("source")\n    first_keys = {article_key(c["title"]) for c in first_chunks[:4]}\n    titles = article_titles or {}\n\n    if src == "hop2":\n        bridge = _raw_title(row.get("bridge") or "")\n        q2 = (row.get("r2_question") or "").strip()\n        if bridge and q2:\n            return {"need_hop2": True, "bridge_entity": bridge, "hop2_query": q2}\n        return None\n\n    if src == "comp2":\n        keys = row.get("keys") or []\n        r_qs = [row.get("r1_question") or "", row.get("r2_question") or ""]\n        hops = row.get("hops") or []\n        missing = [(k, h.get("title") or titles.get(k, k), q)\n                   for k, h, q in zip(keys, hops, r_qs) if k not in first_keys and q]\n        if missing:\n            _, t_miss, q_miss = missing[0]\n            return {"need_hop2": True, "bridge_entity": _raw_title(t_miss), "hop2_query": q_miss.strip()}\n        return {"need_hop2": False, "bridge_entity": "", "hop2_query": ""}\n\n    if src == "jemhop":\n        derivs = row.get("derivations") or []\n        keys = row.get("keys") or []\n        if row.get("type") == "compositional" and len(derivs) >= 2:\n            d2 = derivs[-1]\n            subj = _raw_title(d2.get("subject") or "")\n            rel = (d2.get("relation") or "").strip()\n            if subj and rel:\n                return {"need_hop2": True, "bridge_entity": subj, "hop2_query": "%sの%sは何ですか？" % (subj, rel)}\n            return None\n        # comparison JEMHopQA\n        missing = [(k, d) for k, d in zip(keys, derivs) if k not in first_keys]\n        if missing:\n            _, d = missing[0]\n            subj = _raw_title(d.get("subject") or "")\n            rel = (d.get("relation") or "").strip()\n            if subj and rel:\n                return {"need_hop2": True, "bridge_entity": subj, "hop2_query": "%sの%sは何ですか？" % (subj, rel)}\n            return None\n        return {"need_hop2": False, "bridge_entity": "", "hop2_query": ""}\n\n    if src == "single":\n        return {"need_hop2": False, "bridge_entity": "", "hop2_query": ""}\n\n    return None\n\n\ndef assemble_with_planner(bridge, para, first, expanded_title, planner_entity_chunks, planner_search_chunks,\n                          keys_by_kind, plan, k=8):\n    """Adaptive context assembly combining Pillar A (v14+IDF+section_heading) and Pillar B (Query-Planner).\n\n    When plan[\'need_hop2\'] is False: falls back identically to v14/v21b (`k=8, first=4, qtitle=2, link=2`).\n    When plan[\'need_hop2\'] is True:  reserves slots for planner_entity (1) + planner_search (1) alongside\n      first (3), qtitle (2), and link (1, plus fallback for any unused planner slot), always returning k chunks\n      ordered by original-question reranker score (`score`).\n    """\n    if not plan.get("need_hop2"):\n        pol = {"k": k, "first": min(4, k), "qtitle": 2, "link": 2}\n        return para.assemble_sel(bridge, first, expanded_title, pol, keys_by_kind)\n\n    chosen, seen = [], set()\n\n    def take(c):\n        if len(chosen) < k and c["chunk_id"] not in seen:\n            chosen.append(c)\n            seen.add(c["chunk_id"])\n            return True\n        return False\n\n    # 1. Top 3 first-stage chunks\n    for c in first[:3]:\n        take(c)\n\n    # 2. Up to 2 qtitle articles (best chunk by title + orig_question `sel`)\n    for key in (keys_by_kind.get("qtitle") or [])[:2]:\n        ranked = sorted(expanded_title.get(key, []), key=lambda c: (-c.get("sel", c["score"]), c["chunk_id"]))\n        for c in ranked:\n            if take(c):\n                break\n\n    # 3. Planner bridge_entity best chunk (by hop2_query `sel`)\n    for c in sorted(planner_entity_chunks or [], key=lambda c: (-c.get("sel", c["score"]), c["chunk_id"])):\n        if take(c):\n            break\n\n    # 4. Planner 2nd-stage full-search best chunk (BM25+Ruri ranked by hop2_query `sel`)\n    for c in sorted(planner_search_chunks or [], key=lambda c: (-c.get("sel", c["score"]), c["chunk_id"])):\n        if take(c):\n            break\n\n    # 5. IDF link articles to fill remaining slots (at least 1, up to 2 if planner slot was empty/duplicate)\n    for key in (keys_by_kind.get("link") or [])[:2]:\n        if len(chosen) >= k:\n            break\n        ranked = sorted(expanded_title.get(key, []), key=lambda c: (-c.get("sel", c["score"]), c["chunk_id"]))\n        for c in ranked:\n            if take(c):\n                break\n\n    # 6. Pad from remaining first-stage chunks if still < k\n    for c in first[3:]:\n        if len(chosen) >= k:\n            break\n        take(c)\n\n    return sorted(chosen, key=lambda c: (-c["score"], c["chunk_id"]))\n', "tools/query_planner.py", "exec"), _QP)
qp = types.SimpleNamespace(**_QP)
_MM = {"__name__": "model_merge"}
exec(compile('"""Linear weight averaging / Task Arithmetic model merging for same-architecture checkpoints (Pillar C5).\n\nAllowed explicitly by rule 6.4 ("モデル統合: Weight Averaging, Task Arithmetic, TIES-Merging").\nProduces a single standard Hugging Face model directory with identical architecture to Qwen/Qwen3.5-0.8B\nand zero additional inference latency.\n"""\nimport json\nimport shutil\nfrom pathlib import Path\n\nMERGE_POLICY = "pillarC_model_merge_v1"\n\n\ndef normalize_weights(weights):\n    if not weights or any(w < 0 for w in weights):\n        raise ValueError("weights must be non-empty non-negative numbers")\n    total = float(sum(weights))\n    if total <= 0.0:\n        raise ValueError("weights must sum to > 0")\n    return [float(w) / total for w in weights]\n\n\ndef merge_state_dicts(state_dicts, weights):\n    """Pure tensor-dict linear merge in float32, casting back to state_dicts[0]\'s dtypes."""\n    import torch\n    if len(state_dicts) != len(weights):\n        raise ValueError("state_dicts and weights length mismatch")\n    ws = normalize_weights(weights)\n    keys0 = set(state_dicts[0].keys())\n    for i, sd in enumerate(state_dicts[1:], 1):\n        if set(sd.keys()) != keys0:\n            raise ValueError("Parameter key mismatch in model %d" % i)\n    merged = {}\n    for k in state_dicts[0]:\n        t0 = state_dicts[0][k]\n        if not t0.is_floating_point() or k.startswith("model.visual."):\n            merged[k] = t0.clone()\n            continue\n        acc = torch.zeros_like(t0, dtype=torch.float32)\n        for sd, w in zip(state_dicts, ws):\n            acc.add_(sd[k].float(), alpha=w)\n        merged[k] = acc.to(dtype=t0.dtype)\n    return merged\n\n\ndef _load_hf_model(mdir):\n    import transformers\n    cfg_path = Path(mdir) / "config.json"\n    arch = []\n    if cfg_path.is_file():\n        arch = json.loads(cfg_path.read_text(encoding="utf-8")).get("architectures") or []\n    cls = getattr(transformers, arch[0], None) if arch else None\n    if cls is None:\n        cls = transformers.AutoModelForCausalLM\n    return cls.from_pretrained(str(mdir), dtype="auto", low_cpu_mem_usage=True)\n\n\ndef merge_hf_models(model_dirs, weights, out_dir, provenance=None):\n    """Loads 2+ HF causal/multimodal LM directories, merges weights linearly, and saves a single HF model."""\n    from transformers import AutoTokenizer\n\n    model_dirs = [Path(d) for d in model_dirs]\n    out_dir = Path(out_dir)\n    if out_dir.exists():\n        raise FileExistsError("Merge output already exists: %s" % out_dir)\n    ws = normalize_weights(weights)\n\n    state_dicts = []\n    base_model = None\n    for idx, mdir in enumerate(model_dirs):\n        m = _load_hf_model(mdir)\n        sd = {k: v.cpu() for k, v in m.state_dict().items()}\n        state_dicts.append(sd)\n        if idx == 0:\n            base_model = m\n        else:\n            del m\n\n    merged_sd = merge_state_dicts(state_dicts, ws)\n    del state_dicts\n    base_model.load_state_dict(merged_sd, strict=True)\n    del merged_sd\n\n    out_dir.mkdir(parents=True, exist_ok=False)\n    base_model.save_pretrained(out_dir, safe_serialization=True)\n    del base_model\n\n    tok = AutoTokenizer.from_pretrained(str(model_dirs[0]))\n    tok.save_pretrained(out_dir)\n    meta = {\n        "policy": MERGE_POLICY,\n        "sources": [str(d) for d in model_dirs],\n        "weights": ws,\n        **(provenance or {}),\n    }\n    (out_dir / "sft_provenance.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")\n    return meta\n', "tools/model_merge.py", "exec"), _MM)
mm = types.SimpleNamespace(**_MM)

SFT_ROOT = Path(DRIVE_ROOT) / "LLM講座最終コンペ_sft"
V19_DIR = SFT_ROOT / "2611211100" / "merged_model"
V23_DPO_DIR = SFT_ROOT / "reader_dpo_2611232025" / "merged_model"
V23_MERGED_DIR = SFT_ROOT / "reader_merged_2611232216" / "merged_model"


def _copy_dir_fsync(src_dir, dst_dir):
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fp in src_dir.iterdir():
        if fp.is_file():
            dst = dst_dir / fp.name
            tmp = str(dst) + ".writing"
            with open(fp, "rb") as rf, open(tmp, "wb") as wf:
                shutil.copyfileobj(rf, wf, length=8 * 1024 * 1024)
                wf.flush()
                os.fsync(wf.fileno())
            os.replace(tmp, dst)


def _ensure_merge(tag, weights):
    out_run = SFT_ROOT / tag
    out_model = out_run / "merged_model"
    if (out_model / "sft_provenance.json").is_file() and (out_model / "model.safetensors").is_file():
        print("[pB3] reusing existing merge:", out_model)
        return out_model
    local_out = Path("/tmp/_merge_" + tag)
    if local_out.exists():
        shutil.rmtree(local_out)
    t0 = time.time()
    meta = mm.merge_hf_models([str(V19_DIR), str(V23_DPO_DIR)], weights, local_out, provenance={"run_id": tag})
    from safetensors import safe_open
    with safe_open(str(local_out / "model.safetensors"), framework="pt") as sf:
        n_tensors = len(list(sf.keys()))
    assert n_tensors >= 400, "unexpected tensor count: %d" % n_tensors
    _copy_dir_fsync(local_out, out_model)
    assert (out_model / "model.safetensors").stat().st_size == (local_out / "model.safetensors").stat().st_size
    (out_run / "merge_summary.json").write_text(
        json.dumps(dict(meta, n_tensors=n_tensors, seconds=round(time.time() - t0)), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    shutil.rmtree(local_out)
    print("[pB3] created merge %s (%d tensors, %.0f s)" % (tag, n_tensors, time.time() - t0))
    return out_model


# 1) Create v19 + v23_dpo merges (70/30 and 50/50) on CPU
reranker = None
free_gpu()
M7030_DIR = _ensure_merge("reader_v19dpo_7030", [0.70, 0.30])
M5050_DIR = _ensure_merge("reader_v19dpo_5050", [0.50, 0.50])

# Find latest Query-Planner model from pB2
_planners = sorted(glob.glob(str(SFT_ROOT / "planner_*" / "merged_model" / "planner_provenance.json")))
if not _planners:
    raise FileNotFoundError("planner_* モデルが見つからない。先に pB2_planner_sft.py を実行すること")
PLANNER_DIR = Path(os.path.dirname(_planners[-1]))
print("[pB3] using Query-Planner:", PLANNER_DIR)

# 2) Compute 1st-stage (exact v19: 4 retrievers -> RRF top 200 -> base Ruri rerank top 20, no heading, batch_size=8)
ARTICLE_INDEX_PATH = os.path.join(DRIVE_ROOT, "LLM講座最終コンペ_validation", "eval_sets",
                                  "article_index_%s.json" % HF_REVISION[:12])
with open(ARTICLE_INDEX_PATH, encoding="utf-8") as _f:
    ARTICLE_INDEX = json.load(_f)
MATCHER = bridge.TitleMatcher(ARTICLE_INDEX["titles"])
BRIDGE_POLICY = {"k": 8, "first": 4, "qtitle": 2, "link": 2}
ARTICLE_CAP = 40
PARA_SELECT = "title"

FUSED_200 = {q["q_id"]: fuse({name: SEARCHERS[name](q["question"]) for name in RETRIEVERS})[:200]
             for q in TARGET_QUESTIONS}

rr_spec = {"model": "cl-nagoya/ruri-v3-reranker-310m", "revision": "2c23c61a90583f0348880a2ffb2d7fd29e2d14f1",
           "kind": "cross_encoder", "max_length": 512, "batch_size": 8}
rr = Reranker(rr_spec)
_SCORES = {}


def scored(q, chunks):
    need = [c for c in chunks if (q["q_id"], c["chunk_id"]) not in _SCORES]
    if need:
        sc = rr.score(q["question"], [c["title"] + "\n" + c["text"] for c in need])
        for c, s in zip(need, sc):
            _SCORES[(q["q_id"], c["chunk_id"])] = float(s)
    return [{"chunk_id": c["chunk_id"], "title": c["title"], "section_heading": c.get("section_heading"),
             "text": c["text"], "score": _SCORES[(q["q_id"], c["chunk_id"])]} for c in chunks]


def expand(q, key):
    return scored(q, get_chunks(ARTICLE_INDEX["chunks"][key][:ARTICLE_CAP]))


t0 = time.time()
FIRST_STAGE = {}
for q in TARGET_QUESTIONS:
    cands = get_chunks(FUSED_200[q["q_id"]])
    sc = rr.score(q["question"], [c["title"] + "\n" + c["text"] for c in cands])
    for c, s in zip(cands, sc):
        _SCORES[(q["q_id"], c["chunk_id"])] = float(s)
    order = sorted(range(len(cands)), key=lambda i: (-sc[i], cands[i]["chunk_id"]))
    FIRST_STAGE[q["q_id"]] = [
        {"chunk_id": cands[i]["chunk_id"], "title": cands[i]["title"],
         "section_heading": cands[i].get("section_heading"), "text": cands[i]["text"], "score": float(sc[i])}
        for i in order[:20]
    ]
t_fs = round(time.time() - t0, 1)
print("[pB3] 1st-stage done for %d Qs (%.1f s)" % (len(TARGET_QUESTIONS), t_fs))

# 3) Run Query-Planner 0.8B in an isolated subprocess (100% VRAM cleanup, local SSD model)
rr.model.to("cpu")
free_gpu()

_local_planner = Path("/tmp/pb3_planner_model")
if _local_planner.exists():
    shutil.rmtree(_local_planner)
shutil.copytree(PLANNER_DIR, _local_planner)

_planner_reqs = [{"q_id": q["q_id"], "prompt": qp.planner_prompt(q["question"], FIRST_STAGE[q["q_id"]][:4])}
                 for q in TARGET_QUESTIONS]
Path("/tmp/pb3_planner_in.json").write_text(json.dumps(_planner_reqs, ensure_ascii=False), encoding="utf-8")

_PLANNER_WORKER = """
import contextlib, importlib, json, sys
from pathlib import Path


def main():
    try:
        m = importlib.import_module("vllm.utils.system_utils")
        if hasattr(m, "suppress_stdout"):
            m.suppress_stdout = contextlib.nullcontext
    except ImportError:
        pass
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    model_dir, in_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    reqs = json.loads(Path(in_path).read_text(encoding="utf-8"))
    schema = {
        "type": "object",
        "properties": {
            "need_hop2": {"type": "boolean"},
            "bridge_entity": {"type": "string"},
            "hop2_query": {"type": "string"},
        },
        "required": ["need_hop2", "bridge_entity", "hop2_query"],
        "additionalProperties": False,
    }
    llm = LLM(model=model_dir, revision=None, dtype="float16", max_model_len=4096,
              gpu_memory_utilization=0.35, enforce_eager=True, seed=42,
              limit_mm_per_prompt={"image": 0, "video": 0})
    sp = SamplingParams(temperature=0.0, max_tokens=96, seed=42,
                        structured_outputs=StructuredOutputsParams(json=schema))
    convs = [[{"role": "user", "content": r["prompt"]}] for r in reqs]
    outs = llm.chat(convs, sp, use_tqdm=False, chat_template_kwargs={"enable_thinking": False})
    res = {r["q_id"]: o.outputs[0].text for r, o in zip(reqs, outs)}
    Path(out_path).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
"""
Path("/tmp/pb3_planner_worker.py").write_text(_PLANNER_WORKER, encoding="utf-8")
t0 = time.time()
subprocess.run([sys.executable, "/tmp/pb3_planner_worker.py",
                str(_local_planner), "/tmp/pb3_planner_in.json", "/tmp/pb3_planner_out.json"], check=True)
t_planner = round(time.time() - t0, 1)
shutil.rmtree(_local_planner)
_raw_plans = json.loads(Path("/tmp/pb3_planner_out.json").read_text(encoding="utf-8"))
PLANS = {qid: qp.parse_planner_output(raw) for qid, raw in _raw_plans.items()}
print("[pB3] planner done: hop_v1 need_hop2=%d/%d, c319 need_hop2=%d/%d (%.1f s)"
      % (sum(PLANS[q["q_id"]]["need_hop2"] for q in HOP_QUESTIONS), len(HOP_QUESTIONS),
          sum(PLANS[q["q_id"]]["need_hop2"] for q in C319_QUESTIONS), len(C319_QUESTIONS), t_planner))

# 4) Batch 2nd-stage Ruri Dense + BM25 search for all unique hop2 queries
t0 = time.time()
_hop2_queries = sorted({PLANS[q["q_id"]]["hop2_query"] for q in TARGET_QUESTIONS
                        if PLANS[q["q_id"]]["need_hop2"] and PLANS[q["q_id"]]["hop2_query"]})
_hop2_dense = search_dense_index("ruri", _hop2_queries) if (_hop2_queries and "ruri" in DENSE_INDEXES) else {}
rr.model.to(rr.device)

HOP2_SEARCH_CHUNKS = {}
for q in TARGET_QUESTIONS:
    qid = q["q_id"]
    plan = PLANS[qid]
    if not plan["need_hop2"] or not plan["hop2_query"]:
        HOP2_SEARCH_CHUNKS[qid] = []
        continue
    hq = plan["hop2_query"]
    res = {}
    if "bm25" in SEARCHERS:
        res["bm25"] = bm25.search(hq)[:50]
    if hq in _hop2_dense:
        res["ruri"] = _hop2_dense[hq][:50]
    fused2 = rrf(res, k=RRF_K)[:30] if len(res) > 1 else [cid for cid, _ in next(iter(res.values()), [])][:30]
    if not fused2:
        HOP2_SEARCH_CHUNKS[qid] = []
        continue
    raw2 = get_chunks(fused2)
    orig_sc = scored(q, raw2)
    hq_sc = rr.score(hq, [c["title"] + "\n" + c["text"] for c in raw2])
    HOP2_SEARCH_CHUNKS[qid] = [dict(c, sel=float(s)) for c, s in zip(orig_sc, hq_sc)]
t_hop2_search = round(time.time() - t0, 1)

# 5) Build BOTH context sets (v19_ret and v22_planner_ret) in one shared loop
t0 = time.time()
CONTEXTS_BY_MODE = {"v19_ret": [], "v22_planner_ret": []}
HOP_RET_ROWS = {"v19_ret": [], "v22_planner_ret": []}
C319_ANS_HIT = {"v19_ret": 0, "v22_planner_ret": 0}
ENT_RESOLVED = {"hop": 0, "c319": 0}
HOP_QIDS = {q["q_id"] for q in HOP_QUESTIONS}

for q in TARGET_QUESTIONS:
    qid = q["q_id"]
    qtitle = MATCHER.find(q["question"], limit=5)
    qkeys = qtitle[:2]
    sources = [max(expand(q, key), key=lambda c: (c["score"], -c["chunk_id"])) for key in qkeys
               if ARTICLE_INDEX["chunks"].get(key)]
    sources += FIRST_STAGE[qid][:blink.FIRST_SOURCES]
    cands = blink.link_candidates(sources, MATCHER, article_key, exclude=set(qkeys))
    best = {}
    for ck in cands:
        sc = scored(q, get_chunks(ARTICLE_INDEX["chunks"][ck][:blink.RANK_CAP]))
        best[ck] = max(x["score"] for x in sc) if sc else float("-inf")
    keys = {"qtitle": qtitle, "link": blink.rank_candidates(cands, best), "answer": [], "llm": [], "oracle": []}

    expanded = {}
    for key in bridge.needed_articles(BRIDGE_POLICY, keys):
        ch = expand(q, key)
        ps = {"orig": [c["score"] for c in ch],
              "title": rr.score(para.title_query(title_surface(ARTICLE_INDEX["titles"][key]), q["question"]),
                                [c["title"] + "\n" + c["text"] for c in ch]) if ch else []}
        expanded[key] = para.selection(ch, ps, PARA_SELECT)

    # Mode A: exact v19
    ctx_v19 = para.assemble_sel(bridge, FIRST_STAGE[qid], expanded, BRIDGE_POLICY, keys)

    # Mode B: exact v22 (v19 + Pillar B Query-Planner)
    plan = PLANS[qid]
    ent_chunks = []
    if plan["need_hop2"] and plan["bridge_entity"]:
        ent_keys = MATCHER.resolve(plan["bridge_entity"], limit=1)
        if ent_keys and ARTICLE_INDEX["chunks"].get(ent_keys[0]):
            ENT_RESOLVED["hop" if qid in HOP_QIDS else "c319"] += 1
            ek = ent_keys[0]
            ec = expand(q, ek)
            eq = plan["hop2_query"] or para.title_query(title_surface(ARTICLE_INDEX["titles"][ek]), q["question"])
            es = rr.score(eq, [c["title"] + "\n" + c["text"] for c in ec]) if ec else []
            ent_chunks = [dict(c, sel=float(s)) for c, s in zip(ec, es)]
    ctx_v22 = qp.assemble_with_planner(
        bridge, para, FIRST_STAGE[qid], expanded, ent_chunks, HOP2_SEARCH_CHUNKS[qid],
        keys, plan, k=BRIDGE_POLICY["k"],
    )

    for mode, ctx in (("v19_ret", ctx_v19), ("v22_planner_ret", ctx_v22)):
        slim = [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]} for c in ctx]
        CONTEXTS_BY_MODE[mode].append({"q_id": qid, "question": q["question"], "contexts": slim})
        if qid in HOP_QIDS:
            HOP_RET_ROWS[mode].append({"q_id": qid, "context_ids": [c["chunk_id"] for c in ctx], "fused_ids": FUSED_200[qid]})
        else:
            C319_ANS_HIT[mode] += int(answer_hit(slim, q["answers"]))

t_bridge = round(time.time() - t0, 1)
HOP_RET_DETAIL = {m: hop_retrieval_rows(HOP_QUESTIONS, HOP_RET_ROWS[m], get_chunks) for m in ("v19_ret", "v22_planner_ret")}
RET_REPORT = {
    "hop_v1": {m: summarize_hop_retrieval(HOP_RET_DETAIL[m]) for m in ("v19_ret", "v22_planner_ret")},
    "covered319": {m: {"n": len(C319_QUESTIONS), "context_answer_hit": round(C319_ANS_HIT[m] / len(C319_QUESTIONS), 4)}
                   for m in ("v19_ret", "v22_planner_ret")},
    "planner_stats": {
        "hop_need_hop2_rate": round(sum(PLANS[q["q_id"]]["need_hop2"] for q in HOP_QUESTIONS) / len(HOP_QUESTIONS), 4),
        "hop_entity_resolved_rate": round(ENT_RESOLVED["hop"] / len(HOP_QUESTIONS), 4),
        "c319_need_hop2_rate": round(sum(PLANS[q["q_id"]]["need_hop2"] for q in C319_QUESTIONS) / len(C319_QUESTIONS), 4),
        "c319_entity_resolved_rate": round(ENT_RESOLVED["c319"] / len(C319_QUESTIONS), 4),
    },
    "seconds": {"first_stage": t_fs, "planner": t_planner, "hop2_search": t_hop2_search, "bridge": t_bridge},
}
print("[pB3][retrieval] hop_v1 compositional:", json.dumps({
    m: {k: RET_REPORT["hop_v1"][m]["compositional"][k] for k in ("articles_all", "support_all", "answer_in_context")}
    for m in ("v19_ret", "v22_planner_ret")
}, ensure_ascii=False))
print("[pB3][retrieval] covered319:", json.dumps(RET_REPORT["covered319"], ensure_ascii=False))

# Free reranker & BM25 before running readers
del rr, _SCORES
bm25 = None
gc.collect()
free_gpu()

# 6) Evaluate ALL 4 readers across BOTH retrieval modes using isolated vLLM subprocesses
_ALL_TASKS = []
for mode in ("v19_ret", "v22_planner_ret"):
    for item in CONTEXTS_BY_MODE[mode]:
        _ALL_TASKS.append({"key": mode + "::" + item["q_id"], "question": item["question"], "contexts": item["contexts"]})
Path("/tmp/pb3_gen_in.json").write_text(json.dumps(_ALL_TASKS, ensure_ascii=False), encoding="utf-8")

_READER_WORKER = r"""
import contextlib, importlib, json, re, sys
from pathlib import Path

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

def parse_answer(raw):
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict):
        answer, cid = payload.get("answer"), payload.get("chunk_id")
    else:
        m = re.match(r'\s*\{\s*"answer"\s*:\s*"((?:[^"\\]|\\.)*)', raw)
        answer, cid = None, None
        if m:
            try:
                answer = json.loads('"' + m.group(1) + '"')
            except json.JSONDecodeError:
                answer = m.group(1)
    if not isinstance(answer, str):
        answer = None
    if isinstance(cid, str) and cid.strip().isdigit():
        cid = int(cid.strip())
    if not isinstance(cid, int) or isinstance(cid, bool) or cid < 0:
        cid = None
    return answer, cid

def main():
    try:
        m = importlib.import_module("vllm.utils.system_utils")
        if hasattr(m, "suppress_stdout"):
            m.suppress_stdout = contextlib.nullcontext
    except ImportError:
        pass
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    model_dir, in_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    tasks = json.loads(Path(in_path).read_text(encoding="utf-8"))
    llm = LLM(model=model_dir, revision=None, dtype="float16", max_model_len=8192,
              gpu_memory_utilization=0.35, enforce_eager=True, seed=42,
              limit_mm_per_prompt={"image": 0, "video": 0})
    out = {}
    for start in range(0, len(tasks), 20):
        batch = tasks[start:start + 20]
        convs = [[{"role": "user", "content": answer_prompt(t["question"], t["contexts"])}] for t in batch]
        params = [SamplingParams(temperature=0.0, top_p=1.0, top_k=20, min_p=0.0,
                                 presence_penalty=0.0, repetition_penalty=1.0,
                                 max_tokens=1024, seed=42,
                                 structured_outputs=StructuredOutputsParams(json=answer_schema(t["contexts"])))
                  for t in batch]
        res = llm.chat(convs, params, use_tqdm=False, chat_template_kwargs={"enable_thinking": False})
        for t, o in zip(batch, res):
            ans, cid = parse_answer(o.outputs[0].text)
            out[t["key"]] = {"answer": ans, "chunk": cid}
    Path(out_path).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
"""
Path("/tmp/pb3_reader_worker.py").write_text(_READER_WORKER, encoding="utf-8")

READERS = [
    ("v19", V19_DIR),
    ("v23_merged", V23_MERGED_DIR),
    ("v19dpo_7030", M7030_DIR),
    ("v19dpo_5050", M5050_DIR),
]


def _norm_ans(s):
    return "".join(unicodedata.normalize("NFKC", s or "").casefold().split())


def _char_f1(pred, gold):
    p, g = _norm_ans(pred), _norm_ans(gold)
    if not p or not g:
        return float(p == g)
    ov = sum((Counter(p) & Counter(g)).values())
    return 2.0 * ov / (len(p) + len(g))


def _eval_c319(preds, mode):
    ctx_map = {it["q_id"]: {c["chunk_id"]: c for c in it["contexts"]} for it in CONTEXTS_BY_MODE[mode]}
    n = len(C319_QUESTIONS)
    em_sum = f1_sum = src_hit = unk = null_c = 0.0
    for q in C319_QUESTIONS:
        p = preds.get(q["q_id"]) or {"answer": None, "chunk": None}
        ans, cid = p.get("answer") or "", p.get("chunk")
        if ans == "資料からは特定できません":
            unk += 1
        if cid is None:
            null_c += 1
        golds = q["answers"]
        em_sum += int(any(_norm_ans(ans) == _norm_ans(g) and _norm_ans(g) for g in golds))
        f1_sum += max((_char_f1(ans, g) for g in golds), default=0.0)
        ch = ctx_map[q["q_id"]].get(cid)
        if ch and answer_hit([ch], golds):
            src_hit += 1
    return {
        "n": n, "normalized_em": round(em_sum / n, 4), "char_f1": round(f1_sum / n, 4),
        "source_evidence_hit": round(src_hit / n, 4), "unknown": int(unk), "null_chunk": int(null_c),
    }


GEN_REPORT = {}
for rname, rdir in READERS:
    t0 = time.time()
    local_r = Path("/tmp/pb3_reader_model")
    if local_r.exists():
        shutil.rmtree(local_r)
    shutil.copytree(rdir, local_r)
    out_p = "/tmp/pb3_preds_" + rname + ".json"
    subprocess.run([sys.executable, "/tmp/pb3_reader_worker.py",
                    str(local_r), "/tmp/pb3_gen_in.json", out_p], check=True)
    shutil.rmtree(local_r)
    all_preds = json.loads(Path(out_p).read_text(encoding="utf-8"))
    GEN_REPORT[rname] = {"model": str(rdir), "seconds": round(time.time() - t0, 1)}
    for mode in ("v19_ret", "v22_planner_ret"):
        hop_preds = {q["q_id"]: all_preds[mode + "::" + q["q_id"]] for q in HOP_QUESTIONS}
        c319_preds = {q["q_id"]: all_preds[mode + "::" + q["q_id"]] for q in C319_QUESTIONS}
        g_rows = hop_generation_rows(HOP_QUESTIONS, hop_preds, HOP_RET_DETAIL[mode])
        g_sum = summarize_hop_generation(g_rows)
        c_sum = _eval_c319(c319_preds, mode)
        hop_unk = sum(1 for v in hop_preds.values() if v.get("answer") == "資料からは特定できません")
        GEN_REPORT[rname][mode] = {"hop_v1": g_sum, "hop_unknown": hop_unk, "covered319": c_sum}
        print("[pB3][matrix]", rname, mode, json.dumps({
            "hop_all_em": g_sum["all"]["em"], "hop_comp_em": g_sum["compositional"]["em"],
            "hop_notyn_em": g_sum["not_yes_no"]["em"], "hop_f1": g_sum["all"]["char_f1"],
            "c319_em": c_sum["normalized_em"], "c319_src_hit": c_sum["source_evidence_hit"],
        }, ensure_ascii=False))

report = {
    "planner_model": str(PLANNER_DIR),
    "retrieval": RET_REPORT,
    "generation": GEN_REPORT,
    "note": "Proxy eval on public hop_v1 (117 Qs) + covered319_v1 (319 Qs), not official score.",
}
out_report = SFT_ROOT / "pB3_ab_eval_report.json"
out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("PB3_AB_EVAL_REPORT_BEGIN")
print(json.dumps(report, ensure_ascii=False, indent=1))
print("PB3_AB_EVAL_REPORT_END")
