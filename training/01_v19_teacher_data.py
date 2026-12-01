# runner-job: v19_teacher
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
# # v19 教師作成（runner のジョブ）: v14 公式と同じ作り方の資料8件で、読み手の学習データを作り直す
#
# v11 の読み手（SFT 2611171351）は、v11 の検索（1回目の答え・LLM の記事名で記事をたどる `k8-f4-q2-a1-m1`）の資料で学習した。いまの公式（v14、0.63289）は資料の作り方が違う（記事名リンク `k8-f4-q2-l2`、足した記事の段落は「記事名＋質問」で選ぶ）。v19 では、v14 公式と同じ作り方の資料で教師を作り直し、問題の数も増やす。
#
# ## このジョブがすること
# 1. **問題を選ぶ**（公式の質問は読まない）: pool_v1 の 2段の問題（hop2）の train を全部（v11 は 1,000）、auto-wiki-qa の1記事の問題（single）は v11 と同じ 700（1記事1問。まだ増やさない）、JEMHopQA train（YES/NO を除く）と v9 の JSQuAD の教師（run 2611151120）を全部。dev は v11 と同じ。代理評価（covered319・hop_v1）の記事を使う問題は除く。
# 2. **v14 公式と同じ検索をする**: 4つの検索・RRF・リランクの上位20件 → 質問の記事名の記事2件と、記事名リンクの記事2件（元の質問で採点し直した上位2つ）を足す。足した記事の段落は「記事名＋質問」でリランクして1件選ぶ。資料8件は元の質問の点数の順。
# 3. **正解の資料を確かめる**: 根拠の段落（2段の問題では両方の段）が8件になければ、点数のいちばん低い資料と入れ替える（v11 と同じ）。
# 4. **教師を保存する**: Drive の `LLM講座最終コンペ_sft/v19teacher/v19_dataset`。続く SFT のジョブが自動で見つける。
#
# 資料には、代理評価の記事の段落を入れない。train の行には、dev の問題の記事の段落も入れない。1回目の答えと LLM の記事名（v9）は記録のために作るが、資料8件には使わない。

# %% [markdown]
# ## 0. 環境セットアップ（実行後にセッションを再起動）

# %% [markdown]
# ## 1. 設定
# 最初のセルの `MODEL_CHOICE`（`'sft'` のときは `SFT_RUN_ID` も）だけを変える。検索・生成の設定は 2611081427_01・_03 と同じなので、ほかのセルは変えない。

# %% [cell] v19-teacher-04
# [multihop modules] tools/context_selection.py と tools/hop_context.py をそのまま埋め込んだもの（編集不要）
exec(compile('"""How to pick the LLM contexts from the reranked candidates (retrieval side only).\n\nThe base pipeline takes the top CONTEXT_TOP_K chunks after reranking. For questions that need two\narticles, the second article is often in the 200 candidates but not in the top 5 (hop_v1:\narticles_all 0.658 in the top 5 vs 0.983 in the 200 candidates). These policies change only which\nreranked chunks are passed on; the order passed to the LLM stays the rerank order.\n\nPolicy keys:\n  k                 number of contexts (int >= 1)\n  max_per_article   at most this many chunks of one article (None = no cap); if the cap leaves fewer\n                    than k chunks, the skipped chunks fill the rest in rerank order\n  title_boost       True: articles whose title appears in the question get their best-ranked chunk\n                    first (at most max_boost articles), then the rest as above\n  max_boost         limit for title_boost (default 3)\n\nNo text is printed. Pure Python; used both locally (tests) and embedded in Colab notebooks.\n"""\nimport re\nimport unicodedata\n\nDEFAULT_POLICY = {"k": 5, "max_per_article": None, "title_boost": False, "max_boost": 3}\n_PAREN = re.compile(r"[\\(（][^()（）]*[\\)）]\\s*$")\n_SPACE = re.compile(r"\\s+")\n\n\ndef norm_text(s):\n    return _SPACE.sub("", unicodedata.normalize("NFKC", s or "")).lower()\n\n\ndef article_key(title):\n    """Identity of an article: the normalized chunk title."""\n    return norm_text(title)\n\n\ndef title_surface(title):\n    """The part of a title that can appear in a question: without a trailing parenthetical."""\n    return norm_text(_PAREN.sub("", unicodedata.normalize("NFKC", title or "")))\n\n\ndef check_policy(policy):\n    p = {**DEFAULT_POLICY, **(policy or {})}\n    unknown = set(p) - set(DEFAULT_POLICY)\n    if unknown:\n        raise ValueError("unknown policy keys: %s" % sorted(unknown))\n    if type(p["k"]) is not int or p["k"] < 1:\n        raise ValueError("policy k must be a positive int")\n    if p["max_per_article"] is not None and (type(p["max_per_article"]) is not int or p["max_per_article"] < 1):\n        raise ValueError("policy max_per_article must be None or a positive int")\n    if type(p["title_boost"]) is not bool:\n        raise ValueError("policy title_boost must be True or False")\n    if type(p["max_boost"]) is not int or p["max_boost"] < 1:\n        raise ValueError("policy max_boost must be a positive int")\n    return p\n\n\ndef policy_tag(policy):\n    p = check_policy(policy)\n    cap = "n" if p["max_per_article"] is None else str(p["max_per_article"])\n    tag = "k%d-c%s-t%d" % (p["k"], cap, int(p["title_boost"]))\n    return tag + ("-b%d" % p["max_boost"] if p["title_boost"] and p["max_boost"] != 3 else "")\n\n\ndef boosted_articles(question, titles, max_boost=3):\n    """Article keys whose title surface appears in the question, longest first.\n\n    A matched surface that is part of a longer matched surface is dropped (e.g. a short title\n    inside a longer one). Surfaces shorter than 2 characters are ignored.\n    """\n    q = norm_text(question)\n    surfaces = {}\n    for t in titles:\n        s = title_surface(t)\n        if len(s) >= 2 and s in q:\n            surfaces.setdefault(s, set()).add(article_key(t))\n    kept = [s for s in surfaces if not any(s != o and s in o for o in surfaces)]\n    kept.sort(key=lambda s: (-len(s), q.find(s)))\n    out = []\n    for s in kept:\n        for key in sorted(surfaces[s]):\n            if key not in out:\n                out.append(key)\n    return out[:max_boost]\n\n\ndef select_indices(question, titles, policy):\n    """titles: chunk titles in rerank order. Returns selected positions, in rerank order."""\n    p = check_policy(policy)\n    k, cap = min(p["k"], len(titles)), p["max_per_article"]\n    keys = [article_key(t) for t in titles]\n    chosen, count = [], {}\n\n    def take(i):\n        chosen.append(i)\n        count[keys[i]] = count.get(keys[i], 0) + 1\n\n    if p["title_boost"]:\n        for key in boosted_articles(question, titles, p["max_boost"]):\n            if len(chosen) >= k:\n                break\n            take(keys.index(key))\n    for i in range(len(titles)):\n        if len(chosen) >= k:\n            break\n        if i in chosen or (cap is not None and count.get(keys[i], 0) >= cap):\n            continue\n        take(i)\n    for i in range(len(titles)):   # the cap left too few: fill with the skipped chunks\n        if len(chosen) >= k:\n            break\n        if i not in chosen:\n            take(i)\n    return sorted(chosen)\n\n\ndef select_contexts(question, ranked, policy):\n    """ranked: dicts with at least \'title\', in rerank order. Returns the chosen dicts in rerank order."""\n    return [ranked[i] for i in select_indices(question, [c["title"] for c in ranked], policy)]\n\n\ndef policy_grid(ks=(5, 7, 10), caps=(None, 2, 1), boosts=(False, True)):\n    return [check_policy({"k": k, "max_per_article": c, "title_boost": b}) for k in ks for c in caps for b in boosts]\n', 'tools/context_selection.py', 'exec'), globals())
exec(compile('"""Multi-article context selection: title links and a second-stage rerank (retrieval side only).\n\nhop_v1 shows that the second article of a compositional question is usually among the 200 reranked\ncandidates (94.6%) but not in the top 5 (43.2%). Two mechanical ways to pull it up, both picking\nfrom the same reranked candidates (no new corpus search, no LLM call):\n\n  link   Title links (idea of Asai et al. 2020 / HippoRAG): candidate articles whose title appears\n         in the text of the top `link_from` reranked chunks get their best-ranked chunk added\n         (at most `link` articles, best rerank rank first). "X の監督は Y" in the first chunk pulls up\n         the article Y.\n  hop2   Second-stage rerank (idea of MDR, Xiong et al. 2021): the candidates are scored again by the\n         reranker with query2 = question + a seed chunk (title and text). The seeds are the top\n         `hop2_seeds` reranked chunks (MDR keeps a beam of first hops for the same reason: the top-1\n         chunk can be wrong). Per seed, chunks of the seed\'s own article are ignored; per candidate\n         the best score over the seeds counts. The best `hop2` chunks of articles not chosen yet are\n         added.\n\nOrder of picking: question-title boost (tools/context_selection.py) -> the top-1 chunk -> links ->\nsecond stage -> the rest in rerank order with the per-article cap -> skipped chunks if still short.\nThe chosen chunks are passed to the LLM in rerank order, like context_selection.\n\nPure Python, no text printed. In Colab the context_selection module is exec\'d into globals first.\n"""\ntry:   # local tests; in Colab these names are already globals\n    from tools.context_selection import DEFAULT_POLICY, article_key, boosted_articles, check_policy, norm_text, \\\n        policy_tag, title_surface\nexcept ImportError:\n    pass\n\nHOP_DEFAULT = {**DEFAULT_POLICY, "link": 0, "link_from": 1, "min_link_chars": 2, "hop2": 0, "hop2_seeds": 1}\n\n\ndef check_hop_policy(policy):\n    p = {**HOP_DEFAULT, **(policy or {})}\n    unknown = set(p) - set(HOP_DEFAULT)\n    if unknown:\n        raise ValueError("unknown policy keys: %s" % sorted(unknown))\n    base = check_policy({k: p[k] for k in DEFAULT_POLICY})\n    for key, low in (("link", 0), ("link_from", 1), ("min_link_chars", 1), ("hop2", 0), ("hop2_seeds", 1)):\n        if type(p[key]) is not int or p[key] < low:\n            raise ValueError("policy %s must be an int >= %d" % (key, low))\n    return {**base, **{k: p[k] for k in HOP_DEFAULT if k not in DEFAULT_POLICY}}\n\n\ndef hop_policy_tag(policy):\n    p = check_hop_policy(policy)\n    tag = policy_tag({k: p[k] for k in DEFAULT_POLICY})\n    if p["link"]:\n        tag += "-l%df%d" % (p["link"], p["link_from"]) + ("m%d" % p["min_link_chars"] if p["min_link_chars"] != 2 else "")\n    if p["hop2"]:\n        tag += "-h%d" % p["hop2"] + ("s%d" % p["hop2_seeds"] if p["hop2_seeds"] != 1 else "")\n    return tag\n\n\ndef needs_hop2(policies):\n    return any(check_hop_policy(p)["hop2"] for p in policies)\n\n\ndef hop2_seed_count(policies):\n    """How many seeds the second stage must score (0 when no policy uses it)."""\n    return max([check_hop_policy(p)["hop2_seeds"] for p in policies if check_hop_policy(p)["hop2"]] or [0])\n\n\ndef hop2_order(titles, seed_scores, seeds):\n    """Candidate positions by the best second-stage score over the first `seeds` seeds.\n\n    seed_scores[j]: scores of all candidates for query2 built from the candidate at position j.\n    A seed does not vote for chunks of its own article.\n    """\n    keys = [article_key(t) for t in titles]\n    use = min(seeds, len(seed_scores))\n    best = []\n    for i in range(len(titles)):\n        votes = [seed_scores[j][i] for j in range(use) if keys[i] != keys[j]]\n        best.append(max(votes) if votes else float("-inf"))\n    return sorted(range(len(titles)), key=lambda i: (-best[i], i))\n\n\ndef linked_articles(titles, texts, link_from=1, min_chars=2):\n    """Article keys of candidates whose title surface appears in the text of the top `link_from` chunks.\n\n    titles / texts: candidates in rerank order. A chunk does not link to its own article. Longer\n    surfaces are matched first and their spans hidden, so a short title that occurs only inside a\n    longer matched title does not count. Ordered by the best rerank position of the article.\n    """\n    keys = [article_key(t) for t in titles]\n    first = {}\n    for i, key in enumerate(keys):\n        first.setdefault(key, i)\n    surfaces = {}\n    for key, i in first.items():\n        s = title_surface(titles[i])\n        if len(s) >= min_chars:\n            surfaces.setdefault(s, set()).add(key)\n    found = set()\n    for src in range(min(link_from, len(titles))):\n        body = norm_text(texts[src])\n        for s in sorted(surfaces, key=len, reverse=True):   # longest first; a match hides its span\n            if s in body:\n                found |= {k for k in surfaces[s] if k != keys[src]}\n                body = body.replace(s, "\\0")\n    return sorted(found, key=lambda k: first[k])\n\n\ndef select_hop_indices(question, titles, texts, policy, hop2_scores=None):\n    """Positions of the chosen candidates, in rerank order.\n\n    hop2_scores: per seed position j, the second-stage scores of all candidates (needed when policy\n    hop2 > 0; at least hop2_seeds lists, fewer only when there are fewer candidates).\n    """\n    p = check_hop_policy(policy)\n    k, cap = min(p["k"], len(titles)), p["max_per_article"]\n    keys = [article_key(t) for t in titles]\n    chosen, count = [], {}\n\n    def take(i):\n        chosen.append(i)\n        count[keys[i]] = count.get(keys[i], 0) + 1\n\n    def new_article(i):\n        return len(chosen) < k and i not in chosen and keys[i] not in count\n\n    if p["title_boost"]:\n        for key in boosted_articles(question, titles, p["max_boost"]):\n            if len(chosen) < k:\n                take(keys.index(key))\n    if titles and 0 not in chosen and len(chosen) < k and (p["link"] or p["hop2"]):\n        take(0)                                  # the first hop: best chunk of the question itself\n    if p["link"]:\n        added = 0\n        for key in linked_articles(titles, texts, p["link_from"], p["min_link_chars"]):\n            i = keys.index(key)\n            if added < p["link"] and new_article(i):\n                take(i)\n                added += 1\n    if p["hop2"]:\n        if hop2_scores is None or len(hop2_scores) < min(p["hop2_seeds"], len(titles)):\n            raise ValueError("policy hop2 > 0 needs second-stage scores for %d seeds" % p["hop2_seeds"])\n        added = 0\n        for i in hop2_order(titles, hop2_scores, p["hop2_seeds"]):\n            if added >= p["hop2"] or len(chosen) >= k:\n                break\n            if new_article(i):\n                take(i)\n                added += 1\n    for i in range(len(titles)):\n        if len(chosen) >= k:\n            break\n        if i not in chosen and not (cap is not None and count.get(keys[i], 0) >= cap):\n            take(i)\n    for i in range(len(titles)):                 # the cap left too few: fill with skipped chunks\n        if len(chosen) >= k:\n            break\n        if i not in chosen:\n            take(i)\n    return sorted(chosen)\n\n\ndef select_hop_contexts(question, ranked, policy, hop2_scores=None):\n    """ranked: dicts with \'title\' and \'text\' in rerank order. Returns the chosen dicts in rerank order."""\n    idx = select_hop_indices(question, [c["title"] for c in ranked], [c["text"] for c in ranked], policy, hop2_scores)\n    return [ranked[i] for i in idx]\n\n\ndef hop2_query(question, top, max_chars=None):\n    """query2 for the second stage: the question, then the top-1 chunk (title and text)."""\n    text = top["text"] if max_chars is None else top["text"][:max_chars]\n    return question + "\\n" + top["title"] + "\\n" + text\n\n\nSWEEP_POLICIES = [\n    {"k": 5},\n    {"k": 5, "max_per_article": 2, "title_boost": True},                                    # v7 (k5-c2-t1)\n    {"k": 5, "max_per_article": 2, "link": 1},\n    {"k": 5, "max_per_article": 2, "hop2": 1},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "link": 1},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "link": 2},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "link": 1, "link_from": 2},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "link": 1, "min_link_chars": 3},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "hop2": 1},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "hop2": 2},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "hop2": 1, "hop2_seeds": 2},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "hop2": 1, "hop2_seeds": 3},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "hop2": 2, "hop2_seeds": 3},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "link": 1, "hop2": 1},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "link": 1, "hop2": 1, "hop2_seeds": 3},\n]\nGEN_POLICIES = [\n    {"k": 5, "max_per_article": 2, "title_boost": True},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "link": 1},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "hop2": 1},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "hop2": 1, "hop2_seeds": 3},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "link": 1, "hop2": 1},\n    {"k": 5, "max_per_article": 2, "title_boost": True, "link": 1, "hop2": 1, "hop2_seeds": 3},\n]\n', 'tools/hop_context.py', 'exec'), globals())

# [bridge] 2段目のリランクは使わない。前半の比較は上位5件と v7 の選び方だけにして、時間を節約する
SWEEP_POLICIES = [{"k": 5}, {"k": 5, "max_per_article": 2, "title_boost": True}]
GEN_POLICIES = []

# %% [cell] v19-teacher-05
# [covered319 model toggle] ここだけ変更する: 'base' | 'sft_v4' | 'sft'
MODEL_CHOICE = 'sft'   # 1回目の答えと LLM の提案は v9 で作る（編集不要）
SFT_RUN_ID = '2611152015'   # MODEL_CHOICE = 'sft' のときだけ使う。LLM講座最終コンペ_sft/<SFT_RUN_ID>/merged_model を評価する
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
COVERED_RUN_IDS = {"base": "c319_base", "sft_v4": "c319_sft2611111637"}
if MODEL_CHOICE == 'sft':
    SFT_RUN_ID = str(SFT_RUN_ID).strip()
    if not SFT_RUN_ID:
        raise ValueError("MODEL_CHOICE = 'sft' のときは SFT_RUN_ID を設定すること（LLM講座最終コンペ_sft/ 直下のフォルダ名）")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", SFT_RUN_ID):
        raise ValueError("SFT_RUN_ID に使えるのは英数字・_・- だけ: %r" % SFT_RUN_ID)
    MODEL_SPECS['sft'] = {"model": SFT_ROOT + "/" + SFT_RUN_ID + "/merged_model", "revision": None}
    COVERED_RUN_IDS['sft'] = "c319_sft" + SFT_RUN_ID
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

# %% [cell] v19-teacher-06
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
RUN_ID = 'v19teacher'   # v19 の教師（保存先は LLM講座最終コンペ_sft）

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
USE_RERANKER = True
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
WORK_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_sft"       # 自分の作業フォルダ（Drive）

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

# %% [cell] v19-teacher-07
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

# %% [cell] v19-teacher-08
# [covered319 env-guard] tune200 の 2611081427_01・_03 と同じ実行環境か確認する
EXPECTED_ENV = {"python": "3.12.13", "torch": "2.11.0+cu128", "transformers": "5.13.1", "vllm": "0.26.0+cu129"}
ALLOW_ENV_MISMATCH = False   # ランタイム2026.07を選べない場合だけTrueにし、差分を記録して報告する
_env_mismatch = {k: {"expected": v, "actual": ENV.get(k)} for k, v in EXPECTED_ENV.items() if ENV.get(k) != v}
if _env_mismatch:
    print("[環境差分]", _env_mismatch)
    if not ALLOW_ENV_MISMATCH:
        raise RuntimeError("実行環境が2611081427_01・_03と違う。ランタイムのバージョン2026.07を選び、Step 0からやり直すこと")
print("[env-guard] OK")

# %% [cell] v19-teacher-09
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

# %% [cell] v19-teacher-11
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

# %% [cell] v19-teacher-12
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

# %% [cell] v19-teacher-13
# [v19 questions] 教師の元の問題を pool_v1 と v9 の JSQuAD の教師から選ぶ（v11 より多く。公式の質問は読まない。編集不要）
import hashlib, types
from collections import Counter
_V11 = {"__name__": "v11_teacher", "article_key": article_key}
exec(compile('"""v11 teachers: the reader learns to answer from the contexts of the bridge retrieval (k = 8).\n\nhop_v1 / covered319 showed that the bridge retrieval gathers the articles (articles_all 0.66 -> 0.87)\nbut v9 does not answer more questions, even with the gold articles: the reader is the bottleneck.\nv11 trains the reader on the same kind of input it gets at inference:\n\n  questions  pool_v1 (auto-wiki-qa single, rule-composed hop2, JEMHopQA train without yes/no)\n             + the v9 JSQuAD teacher questions (run 2611151120), all re-retrieved\n  contexts   the inference retrieval (4 retrievers, RRF, rerank) + the bridge expansion\n             (tools/bridge_retrieval.py, policy TEACHER_POLICY), contexts of the proxy-eval\n             articles removed (and, for train rows, of the dev articles)\n  gold       every evidence hop must have a chunk in the contexts; a missing one is put in place of\n             the lowest-scoring non-gold context (RAFT-style). Whether it was there naturally is kept.\n  target     {"answer": reference answer, "chunk_id": the best-scoring gold chunk containing it}\n\nMechanical rules only (rule 6.2): nothing is chosen by reading the text. Pure Python, prints nothing.\n"""\nimport hashlib\nimport json\nimport unicodedata\nfrom collections import Counter\nfrom pathlib import Path\n\ntry:   # local tests; in Colab article_key is a global (tools/context_selection.py is exec\'d first)\n    from tools.context_selection import article_key\nexcept ImportError:\n    pass\n\nV11_POLICY = "v11_bridge_k8_gold_v1"\nTEACHER_POLICY = {"k": 8, "first": 4, "qtitle": 2, "answer": 1, "llm": 1}\nYES_NO_ANSWERS = {"yes", "no", "はい", "いいえ"}\nSOURCES = ("hop2", "single", "jemhop", "jsquad")\nSAMPLE_SIZES = {"hop2_train": 1000, "single_train": 700, "jemhop_train": None, "jsquad_train": None,\n                "hop2_dev": None, "single_dev": 100, "jsquad_dev": None}\n\n\ndef norm(text):\n    return "".join(unicodedata.normalize("NFKC", text or "").casefold().split())\n\n\ndef stable_hash(text):\n    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)\n\n\ndef sha256_text(text):\n    return hashlib.sha256(text.encode("utf-8")).hexdigest()\n\n\n# ---------------------------------------------------------------- questions\n\ndef _q(q_id, source, split, question, answer, title, gold_keys, gold_groups):\n    return {"q_id": q_id, "source": source, "split": split, "question": question, "answers": [answer],\n            "title": title, "gold_keys": list(gold_keys), "gold_groups": [[int(c) for c in g] for g in gold_groups]}\n\n\ndef pool_questions(pool, jsquad):\n    """All candidate questions, unsampled. Returns (questions, skip reasons).\n\n    pool:   {"single_train", "single_dev", "hop2_train", "hop2_dev", "jemhop_train"} -> rows of pool_v1\n    jsquad: {"train", "dev"} -> rows of the v9 retrieval teacher\n    """\n    out, skips = [], Counter()\n    for split in ("train", "dev"):\n        for r in pool.get("single_" + split, []):\n            out.append(_q("single:" + r["id"], "single", split, r["question"], r["answer"], r["title"],\n                          [r["key"]], [r["chunks"]]))\n        for r in pool.get("hop2_" + split, []):\n            out.append(_q("hop2:" + r["id"], "hop2", split, r["question"], r["answer"], r["bridge"],\n                          [r["first_key"], r["key"]], [h["chunks"] for h in r["hops"]]))\n        for r in jsquad.get(split, []):\n            out.append(_q("jsquad:" + r["q_id"], "jsquad", split, r["question"], r["target"]["answer"], r["title"],\n                          [article_key(r["title"])], [[r["target"]["chunk_id"]]]))\n    for r in pool.get("jemhop_train", []):\n        if norm(r["answer"]) in YES_NO_ANSWERS:\n            skips["jemhop_yes_no"] += 1     # the official yes/no answer format is unknown (as in v8)\n            continue\n        out.append(_q("jemhop:" + r["id"], "jemhop", "train", r["question"], r["answer"], r["keys"][-1],\n                      r["keys"], [h["chunks"] for h in r["hops"]]))\n    return out, dict(skips)\n\n\ndef sample_questions(questions, sizes, reserved):\n    """Deterministic sample (sha256 of q_id). Returns (sampled, skip reasons).\n\n    reserved: article keys of the proxy evals; questions touching them are dropped. Train questions\n    touching a dev question\'s article are dropped too. single: one question per article.\n    """\n    skips = Counter()\n    seen_q = set()\n    kept = []\n    for q in sorted(questions, key=lambda q: (q["split"] != "dev", stable_hash(q["q_id"]))):   # dev first\n        nq = norm(q["question"])\n        if set(q["gold_keys"]) & reserved:\n            skips["eval_article"] += 1\n        elif not q["question"].strip() or not norm(q["answers"][0]) or not all(q["gold_groups"]):\n            skips["empty"] += 1\n        elif nq in seen_q:\n            skips["duplicate_question"] += 1\n        else:\n            seen_q.add(nq)\n            kept.append(q)\n    dev_keys = {k for q in kept if q["split"] == "dev" for k in q["gold_keys"]}\n    out, per_article = [], set()\n    groups = {}\n    for q in kept:\n        if q["split"] == "train" and set(q["gold_keys"]) & dev_keys:\n            skips["dev_article"] += 1\n            continue\n        groups.setdefault("%s_%s" % (q["source"], q["split"]), []).append(q)\n    for name in sorted(groups):\n        limit = sizes.get(name)\n        taken = 0\n        for q in groups[name]:          # already in sha256 order\n            if limit is not None and taken >= limit:\n                break\n            if q["source"] == "single":\n                key = (q["split"], q["gold_keys"][0])\n                if key in per_article:\n                    continue\n                per_article.add(key)\n            out.append(q)\n            taken += 1\n        skips["not_sampled_" + name] = len(groups[name]) - taken\n    return out, {k: v for k, v in skips.items() if v}\n\n\n# ---------------------------------------------------------------- contexts\n\ndef teacher_contexts(q, first, expanded, keys, policy, blocked, gold_scored, assemble):\n    """Contexts of one teacher row.\n\n    first:       first-stage chunks with "score", rerank order\n    expanded:    {article key: chunks with "score"}\n    keys:        article keys by kind for bridge_retrieval.assemble\n    blocked:     article keys never shown (proxy evals; dev articles for train rows)\n    gold_scored: one list per gold group, the group\'s chunks with "score"\n    Returns (contexts best-first, natural: [group present before insertion], inserted count).\n    """\n    first = [c for c in first if article_key(c["title"]) not in blocked]\n    expanded = {k: v for k, v in expanded.items() if k not in blocked}\n    ctx = assemble(first, expanded, policy, keys)\n    k = policy["k"]\n    gold_ids = {c["chunk_id"] for g in gold_scored for c in g}\n    have = {c["chunk_id"] for c in ctx}\n    natural = [any(c["chunk_id"] in have for c in g) for g in gold_scored]\n    inserted = 0\n    for g, present in zip(gold_scored, natural):\n        if present:\n            continue\n        best = sorted(g, key=lambda c: (-c["score"], c["chunk_id"]))[0]\n        if len(ctx) >= k:\n            victims = [c for c in ctx if c["chunk_id"] not in gold_ids]\n            if not victims:\n                raise ValueError("no room for the gold chunk: " + q["q_id"])\n            victim = min(victims, key=lambda c: (c["score"], -c["chunk_id"]))\n            ctx = [c for c in ctx if c["chunk_id"] != victim["chunk_id"]]\n        ctx.append(best)\n        inserted += 1\n    ctx = sorted(ctx, key=lambda c: (-c["score"], c["chunk_id"]))\n    return ctx, natural, inserted\n\n\ndef pick_target(q, ctx):\n    """(target chunk, answer_in_target). The best-scoring gold chunk that contains the answer; else\n    the gold chunk of the hop whose article is named by the answer (comparison questions), else the\n    last hop\'s best gold chunk. ctx is best-first."""\n    answer = norm(q["answers"][0])\n    gold = {c for g in q["gold_groups"] for c in g}\n    hits = [c for c in ctx if c["chunk_id"] in gold and answer in norm(c["text"])]\n    if hits:\n        return hits[0], True\n    try:\n        group = q["gold_groups"][q["gold_keys"].index(article_key(q["answers"][0]))]\n    except ValueError:\n        group = q["gold_groups"][-1]\n    return next(c for c in ctx if c["chunk_id"] in set(group)), False\n\n\ndef teacher_row(q, ctx, natural, inserted, policy_tag):\n    target, in_target = pick_target(q, ctx)\n    rank = next(i for i, c in enumerate(ctx) if c["chunk_id"] == target["chunk_id"])\n    return {"q_id": q["q_id"], "source": q["source"], "split": q["split"], "title": q["title"],\n            "question": q["question"], "gold_keys": q["gold_keys"],\n            "contexts": [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]} for c in ctx],\n            "context_keys": [article_key(c["title"]) for c in ctx],\n            "target": {"answer": q["answers"][0], "chunk_id": target["chunk_id"]},\n            "provenance": {"alignment": V11_POLICY, "policy": policy_tag, "target_rank": rank, "human_reviewed": False,\n                           "evidence_quote": target["text"], "chunk_text_sha256": sha256_text(target["text"]),\n                           "answer_in_target": in_target, "natural_gold": natural, "gold_inserted": inserted}}\n\n\ndef interleave(rows):\n    """Round-robin over the sources (in SOURCES order) so that the first dev rows cover every source."""\n    by = {s: [r for r in rows if r["source"] == s] for s in SOURCES}\n    out = []\n    while any(by.values()):\n        for s in SOURCES:\n            if by[s]:\n                out.append(by[s].pop(0))\n    return out\n\n\ndef teacher_stats(rows):\n    out = {}\n    for split in ("train", "dev"):\n        for source in SOURCES + ("all",):\n            g = [r for r in rows if r["split"] == split and (source == "all" or r["source"] == source)]\n            if not g:\n                continue\n            p = [r["provenance"] for r in g]\n            out["%s_%s" % (split, source)] = {\n                "n": len(g),\n                "all_gold_natural": round(sum(all(x["natural_gold"]) for x in p) / len(g), 4),\n                "answer_hop_natural": round(sum(x["natural_gold"][-1] for x in p) / len(g), 4),\n                "rows_with_insertion": sum(x["gold_inserted"] > 0 for x in p),\n                "answer_in_target": round(sum(x["answer_in_target"] for x in p) / len(g), 4),\n                "target_rank": dict(sorted(Counter(x["target_rank"] for x in p).items())),\n                "distinct_articles_mean": round(sum(len(set(r["context_keys"])) for r in g) / len(g), 2),\n                "chars_mean": round(sum(sum(len(c["title"]) + len(c["text"]) for c in r["contexts"]) for r in g) / len(g))}\n    return out\n\n\n# ---------------------------------------------------------------- save / load\n\ndef save_v11_teacher(outdir, rows, cfg, extra):\n    outdir = Path(outdir)\n    outdir.mkdir(parents=True, exist_ok=False)\n    files = {}\n    data = {"train": [r for r in rows if r["split"] == "train"],\n            "dev": interleave([r for r in rows if r["split"] == "dev"])}\n    for split, split_rows in data.items():\n        path = outdir / (split + ".jsonl")\n        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\\n" for r in split_rows), encoding="utf-8")\n        files[split] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "n": len(split_rows)}\n    files["review_only"] = {"sha256": None, "n": 0}\n    summary = {"schema_version": "sft_teacher_v11_bridge", "config": cfg, "files": files,\n               "human_reviewed_examples": 0, "stats": teacher_stats(rows),\n               "source_counts": {s: dict(Counter(r["source"] for r in v)) for s, v in data.items()}, **extra,\n               "note": "Inputs: inference retrieval + bridge expansion (k=8); a missing gold chunk replaces the "\n                       "lowest-scoring non-gold context. Mechanical rules, not semantic verification."}\n    (outdir / "dataset_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")\n    return summary\n\n\ndef validate_v11_row(row, split, cfg):\n    p = row["provenance"]\n    assert row["split"] == split and row["source"] in SOURCES\n    assert p["alignment"] == cfg["alignment_policy"] == V11_POLICY and p["human_reviewed"] is False\n    ids = [c["chunk_id"] for c in row["contexts"]]\n    assert len(ids) == len(set(ids)) and 0 < len(ids) <= cfg["policy"]["k"]\n    assert len(row["context_keys"]) == len(ids)\n    for c in row["contexts"]:\n        assert set(c) == {"chunk_id", "title", "text"} and type(c["chunk_id"]) is int\n    target = row["contexts"][p["target_rank"]]\n    assert target["chunk_id"] == row["target"]["chunk_id"]\n    assert target["text"] == p["evidence_quote"] and sha256_text(target["text"]) == p["chunk_text_sha256"]\n    assert set(row["target"]) == {"answer", "chunk_id"} and isinstance(row["target"]["answer"], str) and row["target"]["answer"]\n    assert p["answer_in_target"] == (norm(row["target"]["answer"]) in norm(target["text"]))\n\n\ndef load_v11_teacher_rows(dataset_dir, cfg):\n    """Rows by split, checked: sha256, counts, every row, no train/dev overlap of questions or articles."""\n    root = Path(dataset_dir)\n    manifest = json.loads((root / "dataset_manifest.json").read_text(encoding="utf-8"))\n    if manifest["config"] != cfg:\n        raise ValueError("教師データの設定が今回の設定と一致しない")\n    data = {}\n    for split in ("train", "dev"):\n        raw = (root / (split + ".jsonl")).read_bytes()\n        if hashlib.sha256(raw).hexdigest() != manifest["files"][split]["sha256"]:\n            raise ValueError("教師データの SHA256 が一致しない: " + split)\n        data[split] = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line]\n        assert len(data[split]) == manifest["files"][split]["n"]\n        for row in data[split]:\n            validate_v11_row(row, split, cfg)\n    qids = [r["q_id"] for rows in data.values() for r in rows]\n    assert len(qids) == len(set(qids))\n    questions = {s: {norm(r["question"]) for r in rows} for s, rows in data.items()}\n    assert not questions["train"] & questions["dev"]\n    dev_keys = {k for r in data["dev"] for k in r["gold_keys"]}\n    for r in data["train"]:\n        assert not set(r["gold_keys"]) & dev_keys and not set(r["context_keys"]) & dev_keys\n    reserved = set(manifest["reserved_eval_keys"])\n    for rows in data.values():\n        for r in rows:\n            assert not (set(r["gold_keys"]) | set(r["context_keys"])) & reserved\n    return data, manifest\n', "tools/v11_teacher.py", "exec"), _V11)
_V11.update(V11_POLICY='v19_v14ctx_k8_gold_v1', SAMPLE_SIZES={'hop2_train': None, 'single_train': 700, 'jemhop_train': None, 'jsquad_train': None, 'hop2_dev': None, 'single_dev': 100, 'jsquad_dev': None})   # v19 の教師の印と問題の数（関数は v11 と同じ）
v11 = types.SimpleNamespace(**_V11)
_BR0 = {"__name__": "bridge_retrieval", "article_key": article_key, "norm_text": norm_text, "title_surface": title_surface}
exec(compile('"""Corpus-wide article expansion for multi-article questions (retrieval side only).\n\nhop_v1 showed that the answer string reaches the top-5 contexts for only 44% of the questions, and\nthat picking among the 200 reranked candidates (tools/hop_context.py) gathers the articles but often\nnot the chunk that holds the needed fact. This module reaches articles in the whole corpus instead:\n\n  qtitle  articles whose title appears in the question (comparison questions, first hop)\n  link    articles whose title appears in the top first-stage chunks (title links)\n  answer  the article named by a first answer of the reader (Iter-RetGen idea)\n  llm     the article named by the LLM when asked what to look up next (agentic search,\n          public Q&A #39 / #60: allowed in the retrieval stage)\n  oracle  (evaluation only) the articles of the gold derivations, to measure the ceiling\n\nEvery chunk of a reached article (up to a cap) is scored by the same reranker with the original\nquestion, so first-stage and expanded chunks are comparable; each article contributes its best\n`per_article` chunks. Contexts are passed to the LLM best score first.\n\nRules kept: chunks are read as they are (no edit, no split); the LLM output is used only to choose\nwhat to search, never put into the contexts. Pure Python, prints no text.\n"""\nimport json\nimport re\nimport unicodedata\n\ntry:   # local tests; in Colab these names are already globals (tools/context_selection.py is exec\'d first)\n    from tools.context_selection import article_key, norm_text, title_surface\nexcept ImportError:\n    pass\n\n_NUMERIC = re.compile(r"^[0-9０-９年月日世紀代\\-‐–—~〜.,%％]+$")\n_QUOTES = "「」『』\\"\'“”‘’()（）[]【】"\nBRIDGE_KEYS = ("qtitle", "link", "answer", "llm", "oracle")\nPOLICY_DEFAULT = {"k": 5, "first": 5, "qtitle": 0, "link": 0, "link_from": 2, "answer": 0, "llm": 0, "oracle": 0,\n                  "per_article": 1}\n\n\n# ---------------------------------------------------------------- article index\n\ndef build_article_index(pairs):\n    """pairs: iterable of (chunk_id, title).\n\n    Returns {"chunks": {article_key: sorted chunk ids}, "titles": {article_key: first title seen}}.\n    """\n    chunks, titles = {}, {}\n    for cid, title in pairs:\n        key = article_key(title)\n        chunks.setdefault(key, []).append(int(cid))\n        titles.setdefault(key, title)\n    for ids in chunks.values():\n        ids.sort()\n    return {"chunks": chunks, "titles": titles}\n\n\ndef subject_article(subject, index, matcher):\n    """Article key of a JEMHopQA derivation subject (evaluation only): exact title, else the surface."""\n    key = article_key((subject or "").replace("_", " "))\n    if key in index["chunks"]:\n        return key\n    found = matcher.resolve(subject)\n    return found[0] if found else None\n\n\ndef iter_chunk_titles(paths):\n    """(chunk_id, title) for every line of the chunk files, in file order."""\n    for path in paths:\n        with open(path, encoding="utf-8") as stream:\n            for line in stream:\n                chunk = json.loads(line)\n                yield chunk["chunk_id"], chunk["title"]\n\n\nclass TitleMatcher:\n    """Finds corpus article titles inside a text: longest surface first, a match hides its span.\n\n    titles: {article_key: original title} (one representative title per article). Surfaces shorter\n    than min_chars or made only of digits/date characters are ignored (years are articles too, but\n    they link almost every chunk).\n    """\n\n    def __init__(self, titles, min_chars=2, max_chars=40):\n        self.surfaces = {}\n        for key, title in titles.items():\n            s = title_surface(title)\n            if min_chars <= len(s) <= max_chars and not _NUMERIC.match(s):\n                self.surfaces.setdefault(s, set()).add(key)\n        self.lengths = sorted({len(s) for s in self.surfaces}, reverse=True)\n\n    def find(self, text, limit=None, exclude=()):\n        """Article keys named in text, longest surface first (ties: first position)."""\n        body = norm_text(text)\n        hits = []\n        for n in self.lengths:\n            i = 0\n            while i + n <= len(body):\n                s = body[i:i + n]\n                if "\\0" not in s and s in self.surfaces:\n                    hits.append((n, i, s))\n                    body = body[:i] + "\\0" * n + body[i + n:]\n                    i += n\n                else:\n                    i += 1\n        out = []\n        for _, _, s in sorted(hits, key=lambda h: (-h[0], h[1])):\n            for key in sorted(self.surfaces[s]):\n                if key not in out and key not in exclude:\n                    out.append(key)\n        return out[:limit] if limit is not None else out\n\n    def resolve(self, text, limit=1):\n        """Article keys for a short name (an LLM answer): the exact surface, else names inside it."""\n        s = title_surface(text)\n        if s in self.surfaces:\n            return sorted(self.surfaces[s])[:limit]\n        return self.find(text, limit=limit)\n\n\n# ---------------------------------------------------------------- the LLM bridge\n\ndef bridge_prompt(question, contexts, max_chars=400):\n    """Fixed instruction + retrieved chunks + question only (no examples: public Q&A #43)."""\n    docs = "\\n\\n".join("%s\\n%s" % (c["title"], c["text"][:max_chars]) for c in contexts)\n    return ("次の資料と質問を読んでください。質問に答えるために、次に調べるべき Wikipedia の記事の名前を1つだけ書いてください。"\n            "質問の答えそのものではなく、答えを探すために調べる人物・作品・場所・組織・出来事などの名前を書きます。"\n            "記事の名前だけを出力してください。\\n\\n資料:\\n" + docs + "\\n\\n質問: " + question)\n\n\ndef parse_bridge(raw, max_chars=40):\n    """The name in an LLM output: the JSON \'answer\' if it is JSON, else the first line without quotes."""\n    text = (raw or "").strip()\n    try:\n        payload = json.loads(text)\n        if isinstance(payload, dict) and isinstance(payload.get("answer"), str):\n            text = payload["answer"]\n    except (json.JSONDecodeError, TypeError):\n        pass\n    line = next((l for l in text.splitlines() if l.strip()), "")\n    line = unicodedata.normalize("NFKC", line).strip().strip(_QUOTES).strip()\n    line = re.sub(r"^(記事名|記事|答え|回答)\\s*[:：]\\s*", "", line).strip().strip(_QUOTES).strip()\n    return line[:max_chars]\n\n\n# ---------------------------------------------------------------- policies\n\ndef check_policy(policy):\n    p = {**POLICY_DEFAULT, **(policy or {})}\n    unknown = set(p) - set(POLICY_DEFAULT)\n    if unknown:\n        raise ValueError("unknown policy keys: %s" % sorted(unknown))\n    for key, value in p.items():\n        if type(value) is not int or value < (1 if key in ("k", "link_from", "per_article") else 0):\n            raise ValueError("policy %s must be a non-negative int (k, link_from, per_article >= 1)" % key)\n    if p["first"] > p["k"]:\n        raise ValueError("policy first must be <= k")\n    return p\n\n\ndef policy_tag(policy):\n    p = check_policy(policy)\n    tag = "k%d-f%d" % (p["k"], p["first"])\n    for key, short in (("qtitle", "q"), ("link", "l"), ("answer", "a"), ("llm", "m"), ("oracle", "o")):\n        if p[key]:\n            tag += "-%s%d" % (short, p[key])\n    if p["link"] and p["link_from"] != 2:\n        tag += "f%d" % p["link_from"]\n    if p["per_article"] != 1:\n        tag += "-p%d" % p["per_article"]\n    return tag\n\n\ndef needed_articles(policy, keys_by_kind):\n    """Article keys to expand for a policy, in priority order (kind order of BRIDGE_KEYS)."""\n    p = check_policy(policy)\n    out = []\n    for kind in BRIDGE_KEYS:\n        for key in keys_by_kind.get(kind, [])[:p[kind]]:\n            if key not in out:\n                out.append(key)\n    return out\n\n\ndef assemble(first, expanded, policy, keys_by_kind):\n    """Pick the contexts.\n\n    first:    first-stage chunks in rerank order, dicts with chunk_id, title, text, score.\n    expanded: {article_key: chunks of that article with score, any order}.\n    Order of picking: the top `first` first-stage chunks; then, per article in priority order\n    (needed_articles), its best `per_article` chunks not chosen yet; then the next first-stage chunks\n    until k. Returned best score first (ties: chunk_id).\n    """\n    p = check_policy(policy)\n    chosen, seen = [], set()\n\n    def take(c):\n        if len(chosen) < p["k"] and c["chunk_id"] not in seen:\n            chosen.append(c)\n            seen.add(c["chunk_id"])\n\n    for c in first[:p["first"]]:\n        take(c)\n    for key in needed_articles(p, keys_by_kind):\n        ranked = sorted(expanded.get(key, []), key=lambda c: (-c["score"], c["chunk_id"]))\n        added = 0\n        for c in ranked:\n            if added >= p["per_article"] or len(chosen) >= p["k"]:\n                break\n            if c["chunk_id"] not in seen:\n                take(c)\n                added += 1\n    for c in first[p["first"]:]:\n        take(c)\n    return sorted(chosen, key=lambda c: (-c["score"], c["chunk_id"]))\n\n\nSWEEP_POLICIES = [\n    {"k": 5, "first": 5},\n    {"k": 8, "first": 8},\n    {"k": 8, "first": 5, "qtitle": 3},\n    {"k": 8, "first": 4, "qtitle": 2, "link": 2},\n    {"k": 8, "first": 4, "qtitle": 2, "link": 4, "link_from": 3},\n    {"k": 8, "first": 4, "qtitle": 2, "answer": 2},\n    {"k": 8, "first": 4, "qtitle": 2, "llm": 2},\n    {"k": 8, "first": 4, "qtitle": 2, "answer": 1, "llm": 1},\n    {"k": 10, "first": 4, "qtitle": 2, "link": 2, "answer": 1, "llm": 1},\n    {"k": 10, "first": 4, "qtitle": 2, "link": 2, "answer": 1, "llm": 1, "per_article": 2},\n    {"k": 8, "first": 4, "oracle": 3},\n    {"k": 10, "first": 4, "oracle": 3, "per_article": 2},\n]\nGEN_POLICIES = [\n    {"k": 8, "first": 8},\n    {"k": 8, "first": 5, "qtitle": 3},\n    {"k": 8, "first": 4, "qtitle": 2, "link": 2},\n    {"k": 8, "first": 4, "qtitle": 2, "answer": 1, "llm": 1},\n    {"k": 10, "first": 4, "qtitle": 2, "link": 2, "answer": 1, "llm": 1},\n    {"k": 8, "first": 4, "oracle": 3},\n]\n', "tools/bridge_retrieval.py", "exec"), _BR0)

POOL_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_sft/pools/pool_v1"
V9_TEACHER_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_sft/2611151120/retrieval_dataset"
EVAL_ROOT = DRIVE_ROOT + "/LLM講座最終コンペ_validation/eval_sets"


def _jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


with open(os.path.join(POOL_DIR, "manifest.json"), encoding="utf-8") as _f:
    POOL_MANIFEST = json.load(_f)
if POOL_MANIFEST["version"] != "pool_v1" or POOL_MANIFEST["corpus_revision"] != HF_REVISION:
    raise ValueError("pool_v1 の版・コーパスの revision が想定と違う")
V11_POOL = {n: _jsonl(os.path.join(POOL_DIR, n + ".jsonl"))
            for n in ("single_train", "single_dev", "hop2_train", "hop2_dev", "jemhop_train")}
_expected = {"single_train": POOL_MANIFEST["single"]["train"], "single_dev": POOL_MANIFEST["single"]["dev"],
             "hop2_train": POOL_MANIFEST["hop2"]["train"], "hop2_dev": POOL_MANIFEST["hop2"]["dev"],
             "jemhop_train": POOL_MANIFEST["jemhop"]["kept"]}
if {n: len(v) for n, v in V11_POOL.items()} != _expected:
    raise ValueError("pool_v1 の件数が manifest と違う")

with open(os.path.join(V9_TEACHER_DIR, "dataset_manifest.json"), encoding="utf-8") as _f:
    _v9m = json.load(_f)
if _v9m["config"].get("teacher_version") != "v9_jsquad_candidates5000" or _v9m["config"].get("corpus_revision") != HF_REVISION:
    raise ValueError("v9 の教師（2611151120）の版が想定と違う")
V11_JSQUAD = {}
for _split in ("train", "dev"):
    with open(os.path.join(V9_TEACHER_DIR, _split + ".jsonl"), "rb") as _f:
        _raw = _f.read()
    if hashlib.sha256(_raw).hexdigest() != _v9m["files"][_split]["sha256"]:
        raise ValueError("v9 の教師の SHA256 が一致しない: " + _split)
    V11_JSQUAD[_split] = [json.loads(l) for l in _raw.decode("utf-8").splitlines() if l]

# 代理評価（covered319・hop_v1）の記事。pool_v1 と同じ決め方
with open(os.path.join(EVAL_ROOT, "article_index_%s.json" % HF_REVISION[:12]), encoding="utf-8") as _f:
    _index = json.load(_f)
_matcher = _BR0["TitleMatcher"](_index["titles"])
with open(os.path.join(EVAL_ROOT, "covered319_v1", "covered_eval.json"), encoding="utf-8") as _f:
    V11_RESERVED = {article_key(r["title"]) for r in json.load(_f)}
with open(os.path.join(EVAL_ROOT, "hop_v1", "hop_eval.json"), encoding="utf-8") as _f:
    for _r in json.load(_f):
        for _d in _r["derivations"]:
            _k = _BR0["subject_article"](_d["subject"], _index, _matcher)
            if _k:
                V11_RESERVED.add(_k)
del _index, _matcher

_cands, V11_CAND_SKIPS = v11.pool_questions(V11_POOL, V11_JSQUAD)
TARGET_QUESTIONS, V11_SAMPLE_SKIPS = v11.sample_questions(_cands, v11.SAMPLE_SIZES, V11_RESERVED)
del _cands
EVAL_SPLIT = "v19_teacher"
SAMPLE_SHA256 = hashlib.sha256(json.dumps([q["q_id"] for q in TARGET_QUESTIONS]).encode()).hexdigest()
COVERED_MANIFEST = {"name": EVAL_SPLIT, "dataset": "pool_v1 + v9 JSQuAD teacher 2611151120",
                    "source": "train/dev questions for the v19 teacher", "sample_sha256": SAMPLE_SHA256}
write_json(os.path.join(RUN_DIR, "teacher_questions.json"), TARGET_QUESTIONS)
write_json(os.path.join(RUN_DIR, "run_manifest.json"),
           {"run_id": RUN_ID, "purpose": "v19 teacher build", "sample_sha256": SAMPLE_SHA256, "first_model": MODEL_CHOICE,
            "sft_run_id": SFT_RUN_ID, "generator": MODEL_SPECS[MODEL_CHOICE], "environment": ENV,
            "note": "pool_v1 and v9 teacher questions only; the official questions are never read"})
V11_QUESTION_COUNTS = dict(sorted(Counter("%s_%s" % (q["source"], q["split"]) for q in TARGET_QUESTIONS).items()))
print("[v11 questions] 問題の数:", V11_QUESTION_COUNTS, "/ 合計", len(TARGET_QUESTIONS))
print("[v11 questions] 除いた理由:", V11_CAND_SKIPS, V11_SAMPLE_SKIPS, "/ 代理評価の記事", len(V11_RESERVED))

# %% [cell] v19-teacher-14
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

# %% [cell] v19-teacher-15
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

# %% [cell] v19-teacher-17
# [v11 coverage] 問題は作成時に、根拠の段落に答えの文字列があることを確かめてある（全チャンクの走査は省く）
coverage = {q["q_id"]: {"title_present": True, "answer_present": True} for q in TARGET_QUESTIONS}
write_json(os.path.join(RUN_DIR, "corpus_coverage.json"), coverage)
print("問題:", len(coverage))

# %% [markdown]
# ## 4. 検索・統合・リランク
# 配布ベースラインの実装を使用します。必要なモデルを順に解放します。

# %% [cell] v19-teacher-19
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

# %% [cell] v19-teacher-20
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

# %% [cell] v19-teacher-21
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

# %% [cell] v19-teacher-22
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

# %% [cell] v19-teacher-23

# [multihop hop2] 2段目のリランク: 「質問＋1位の資料」で、同じ候補をもう一度採点する（編集不要）
def hop2_scores(query2, ranked):
    saved = reranker.spec
    reranker.spec = {**saved, "max_length": HOP2_MAX_LENGTH}
    try:
        return reranker.score(query2, [c["title"] + "\n" + c["text"] for c in ranked])
    finally:
        reranker.spec = saved

# %% [cell] v19-teacher-24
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

# %% [cell] v19-teacher-25
# 検索設定の保存（配布コードと同じ構造）
retrieval_config = {
    "bm25_index": BM25_INDEX if "bm25" in RETRIEVERS else None,
    "dense_indexes": {n: {"index": EMB_INDICES[n], "embed": DENSE_INDEXES[n]["embed"],
                           "index_embed": DENSE_INDEXES[n]["index_embed"]} for n in DENSE_NAMES},
    "reranker": RERANKER,
    "params": {"retrievers": RETRIEVERS, "fusion": FUSION if len(RETRIEVERS) > 1 else None,
               "bm25_k1": BM25_K1, "bm25_b": BM25_B, "rrf_k": RRF_K,
               "retriever_top_k": {n: RETRIEVER_TOP_K[n] for n in RETRIEVERS},
               "fused_top_k": FUSED_TOP_K, "rerank_candidates": RERANK_CANDIDATES,
               "context_top_k": CONTEXT_TOP_K, "context_policy": check_hop_policy(CONTEXT_POLICY),
               "hop2": {"max_length": HOP2_MAX_LENGTH, "query_chars": HOP2_QUERY_CHARS, "used": NEED_HOP2,
                        "seeds": HOP2_SEEDS}},
    "env": ENV,
}
write_json(os.path.join(RUN_DIR, "retrieval_config.json"), retrieval_config)
retrieval_rows, generation_inputs = [], []
RERANKED, HOP2_SCORES, HOP2_SECONDS = {}, {}, 0.0   # [multihop] リランク順の候補と、シードごとの2段目の点数
if NEED_HOP2 and reranker is None:
    raise ValueError('2段目のリランクにはリランカーが要る')
t0 = time.time()
for q in TARGET_QUESTIONS:
    ranked = {n: SEARCHERS[n](q["question"]) for n in RETRIEVERS}
    fused_ids = fuse(ranked)
    fused_contexts = get_chunks(fused_ids)
    candidates = fused_contexts[:RERANK_CANDIDATES] if reranker is not None else fused_contexts[:CONTEXT_TOP_K]
    if reranker is not None and candidates:
        scores = reranker.score(q["question"], [c["title"] + "\n" + c["text"] for c in candidates])
        order = sorted(range(len(candidates)), key=lambda i: (-scores[i], candidates[i]["chunk_id"]))
        reranked = [candidates[i] for i in order]
    else:
        reranked = candidates
    RERANKED[q["q_id"]] = [{k: c[k] for k in ("chunk_id", "title", "text")} for c in reranked]
    if NEED_HOP2 and RERANKED[q["q_id"]]:   # [multihop] 2段目のリランク（上位 HOP2_SEEDS 件をそれぞれシードにする）
        _t2, _r = time.time(), RERANKED[q["q_id"]]
        HOP2_SCORES[q["q_id"]] = [hop2_scores(hop2_query(q["question"], _r[j], HOP2_QUERY_CHARS), _r)
                                    for j in range(min(HOP2_SEEDS, len(_r)))]
        HOP2_SECONDS += time.time() - _t2
    contexts = select_hop_contexts(q["question"], RERANKED[q["q_id"]], CONTEXT_POLICY, HOP2_SCORES.get(q["q_id"]))
    generation_inputs.append({"q_id": q["q_id"], "question": q["question"], "contexts": contexts})
    row = {"q_id": q["q_id"], "corpus_covered": coverage[q["q_id"]]["answer_present"],
           "context_answer_hit": answer_hit(contexts, q["answers"]),
           "context_title_answer_hit": answer_hit(contexts, q["answers"], q["title"]),
           "fused_ids": fused_ids, "context_ids": [c["chunk_id"] for c in contexts],
           "reranked_ids": [c["chunk_id"] for c in RERANKED[q["q_id"]]],
           "hop2_top_ids": [[RERANKED[q["q_id"]][i]["chunk_id"] for i in sorted(range(len(_s)), key=lambda i: (-_s[i], i))[:5]]
                            for _s in HOP2_SCORES.get(q["q_id"], [])]}
    for k in EVAL_KS:
        row[f"answer_hit@{k}"] = answer_hit(fused_contexts[:k], q["answers"])
        row[f"title_answer_hit@{k}"] = answer_hit(fused_contexts[:k], q["answers"], q["title"])
    retrieval_rows.append(row)
RETRIEVAL_SECONDS = time.time() - t0
write_json(os.path.join(RUN_DIR, "retrieval_metrics_per_question.json"), retrieval_rows)
retrieval_keys = [f"{prefix}@{k}" for k in EVAL_KS for prefix in ("answer_hit", "title_answer_hit")]
retrieval_keys += ["context_answer_hit", "context_title_answer_hit"]
retrieval_summary = {
    "all": summarize(retrieval_rows, retrieval_keys),
    "corpus_covered": summarize([r for r in retrieval_rows if r["corpus_covered"]], retrieval_keys),
    "corpus_coverage": sum(c["answer_present"] for c in coverage.values()) / len(coverage),
    "ranking": "fused before reranking; context_* is after optional reranking",
    "fusion_rerank_seconds": RETRIEVAL_SECONDS,
    "hop2_rerank_seconds": HOP2_SECONDS,
}
write_json(os.path.join(RUN_DIR, "retrieval_summary.json"), retrieval_summary)
print(json.dumps(retrieval_summary, ensure_ascii=False, indent=2))

# %% [cell] v19-teacher-26
# [multihop sweep] 選び方ごとの検索指標を、同じ候補で比べる（件数と割合だけを表示する）
def _ms_rows(policy):
    rows = []
    for q in TARGET_QUESTIONS:
        ctx = select_hop_contexts(q["question"], RERANKED[q["q_id"]], policy, HOP2_SCORES.get(q["q_id"]))
        r = {"chars": sum(len(c["title"]) + len(c["text"]) for c in ctx),
             "distinct_articles": len({article_key(c["title"]) for c in ctx})}
        if "derivations" in q:   # hop_v1: 根拠の記事がそろったか
            hits = _derivation_hits(q, ctx)
            yes_no = hop_norm(q["answers"][0]) in YES_NO
            r.update(type=q["type"], yes_no=yes_no, articles_all=all(t for t, _ in hits),
                     support_all=all(s for _, s in hits),
                     answer_in_context=None if yes_no else answer_hit(ctx, q["answers"]))
        else:                    # covered319: 正解の文字列が資料にあるか
            r.update(answer_in_context=answer_hit(ctx, q["answers"]),
                     title_answer_in_context=answer_hit(ctx, q["answers"], q["title"]))
        rows.append(r)
    return rows


def _ms_mean(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def _seed_hits(q, chunks):
    # シード（上位の資料）が根拠の記事か。hop_v1 は根拠の記事のどれか、covered319 は正解の記事
    if "derivations" in q:
        return any(t for t, _ in _derivation_hits(q, chunks))
    return any(article_key(c["title"]) == article_key(q["title"]) for c in chunks)


def _seed_check():
    out = {}
    groups = {"all": TARGET_QUESTIONS}
    if "derivations" in TARGET_QUESTIONS[0]:
        groups.update(comparison=[q for q in TARGET_QUESTIONS if q["type"] == "comparison"],
                      compositional=[q for q in TARGET_QUESTIONS if q["type"] == "compositional"])
    for name, qs in groups.items():
        if qs:
            out[name] = {"n": len(qs), **{"top%d_is_evidence_article" % n: round(
                sum(_seed_hits(q, RERANKED[q["q_id"]][:n]) for q in qs) / len(qs), 4) for n in (1, 2, 3)}}
    return out


SEED_CHECK = _seed_check()
MULTIHOP_SWEEP = []
for _policy in SWEEP_POLICIES:
    _rows = _ms_rows(_policy)
    _s = {"policy": hop_policy_tag(_policy), "n": len(_rows), "chars_mean": round(sum(r["chars"] for r in _rows) / len(_rows)),
          "distinct_articles": _ms_mean(_rows, "distinct_articles"), "answer_in_context": _ms_mean(_rows, "answer_in_context")}
    if "articles_all" in _rows[0]:
        _s.update(articles_all=_ms_mean(_rows, "articles_all"), support_all=_ms_mean(_rows, "support_all"),
                  articles_all_comparison=_ms_mean([r for r in _rows if r["type"] == "comparison"], "articles_all"),
                  articles_all_compositional=_ms_mean([r for r in _rows if r["type"] == "compositional"], "articles_all"))
    else:
        _s["title_answer_in_context"] = _ms_mean(_rows, "title_answer_in_context")
    MULTIHOP_SWEEP.append(_s)
write_json(os.path.join(RUN_DIR, "multihop_sweep.json"),
           {"run_id": RUN_ID, "eval_set": EVAL_SPLIT, "sample_sha256": SAMPLE_SHA256, "reranked_candidates": RERANK_CANDIDATES,
            "hop2": {"max_length": HOP2_MAX_LENGTH, "query_chars": HOP2_QUERY_CHARS, "seeds": HOP2_SEEDS,
                     "seconds": HOP2_SECONDS},
            "seed_check": SEED_CHECK, "sweep": MULTIHOP_SWEEP})
print("MULTIHOP_SWEEP_BEGIN")
print(json.dumps({"eval_set": EVAL_SPLIT, "n": len(TARGET_QUESTIONS), "hop2_seeds": HOP2_SEEDS, "hop2_seconds": round(HOP2_SECONDS),
                  "first_rerank_seconds": round(RETRIEVAL_SECONDS - HOP2_SECONDS)}, ensure_ascii=False))
print(json.dumps({"seed_check": SEED_CHECK}, ensure_ascii=False))
for _s in MULTIHOP_SWEEP:
    print(json.dumps(_s, ensure_ascii=False))
print("MULTIHOP_SWEEP_END")

# %% [cell] v19-teacher-27
# [step6.2 validate]

# 検索側と回答生成側の共通インターフェース。件数や検索方法は固定しない。
def validate_generation_inputs(items):
    if not isinstance(items, list):
        raise ValueError("generation_inputs は dict のリストにすること")
    seen_questions = set()
    for i, item in enumerate(items):
        label = "generation_inputs[%d]" % i
        if not isinstance(item, dict) or not {"q_id", "question", "contexts"} <= item.keys():
            raise ValueError(label + " に q_id・question・contexts が必要である")
        qid = item["q_id"]
        if not isinstance(qid, str) or not qid or qid in seen_questions:
            raise ValueError(label + ".q_id は重複のない空でない文字列にすること")
        seen_questions.add(qid)
        if not isinstance(item["question"], str):
            raise ValueError(label + ".question は文字列にすること")
        if not isinstance(item["contexts"], list):
            raise ValueError(label + ".contexts は dict のリストにすること")
        seen_chunks = set()
        for j, context in enumerate(item["contexts"]):
            path = label + ".contexts[%d]" % j
            if not isinstance(context, dict) or not {"chunk_id", "title", "text"} <= context.keys():
                raise ValueError(path + " に chunk_id・title・text が必要である")
            cid = context["chunk_id"]
            if type(cid) is not int or cid < 0 or cid in seen_chunks:
                raise ValueError(path + ".chunk_id は質問内で重複のない非負整数にすること")
            seen_chunks.add(cid)
            if not isinstance(context["title"], str) or not isinstance(context["text"], str):
                raise ValueError(path + " の title・text は文字列にすること")
    return items


validate_generation_inputs(generation_inputs)

# %% [markdown]
# ## 5. 回答生成
# プロンプト・推論パラメータはベースラインと同じ初期値。正解やJSQuADのcontextは渡しません。

# %% [cell] v19-teacher-29
# [step7.1 generation-config] 編集可: プロンプト・生成ハイパーパラメータ
# 回答生成モデルはコンペのルールで Qwen/Qwen3.5-0.8B に固定（model と revision は変更不可）
GENERATOR = {'model': '/content/drive/MyDrive/LLM講座最終コンペ_sft/2611111637/merged_model', 'revision': None, 'max_new_tokens': 1024, 'temperature': 0.0, 'top_p': 1.0, 'top_k': 20, 'min_p': 0.0, 'presence_penalty': 0.0, 'repetition_penalty': 1.0, 'max_model_len': 8192, 'gpu_memory_utilization': 0.3, 'dtype': 'float16', 'enforce_eager': True, 'enable_thinking': False, 'use_structured_outputs': True, 'text_only': True}

SEED = 42
GEN_BATCH_SIZE = 20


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

GENERATOR.update(MODEL_SPECS[MODEL_CHOICE])
if GENERATOR["model"].startswith("/content/drive/") and not os.path.isdir(GENERATOR["model"]):
    raise FileNotFoundError("SFTモデルが見つからない: " + GENERATOR["model"])
print("GENERATOR:", GENERATOR["model"], "/ batch:", GEN_BATCH_SIZE)

PROMPT_SOURCE = 'def answer_prompt(question, contexts):\n    context_text = "\\n\\n".join("[chunk_id=%d] %s\\n%s" % (c["chunk_id"], c["title"], c["text"]) for c in contexts)\n    return (\n        "次の資料だけを根拠に質問に答えてください。資料から答えを確定できない場合は"\n        "answer を「資料からは特定できません」、chunk_id を null としてください。\\n"\n        "回答の説明は含めず、JSONだけを返してください。キーは answer と chunk_id の2つです。"\n        "answer は短い回答文字列、chunk_id は回答の根拠として最も直接的な資料の chunk_id(整数)を1つだけにしてください。\\n"\n        \'形式: {"answer":"回答文字列","chunk_id":整数}\\n\\n\'\n        "資料:\\n" + context_text + "\\n\\n質問: " + question\n    )\n'
Path(RUN_DIR, "prompt.txt").write_text(PROMPT_SOURCE, encoding="utf-8")
PROMPT_SHA256 = hashlib.sha256(PROMPT_SOURCE.encode()).hexdigest()

# %% [cell] v19-teacher-30
if RUN_GENERATION:
    # [step7.2 generator] 編集不要

    # [step7.1 generation-config] の生成設定を、検索設定とは別に保存する。
    write_json(os.path.join(RUN_DIR, "generation_config.json"), {
        "generator": GENERATOR, "seed": SEED, "batch_size": GEN_BATCH_SIZE,
    })


    def answer_schema(contexts):
        # 出力を {"answer": 文字列, "chunk_id": 渡した資料の chunk_id か null} の JSON に制約する
        return {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "chunk_id": {"enum": [c["chunk_id"] for c in contexts] + [None]},
            },
            "required": ["answer", "chunk_id"],
            "additionalProperties": False,
        }


    def parse_answer(raw):
        # 生成モデルの出力から (answer, chunk_id) を取り出す。読み取れないものは None
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict):
            answer, cid = payload.get("answer"), payload.get("chunk_id")
        else:
            # max_new_tokens に達して JSON が途中で切れた場合: answer を書けたところまで取り出す
            m = re.match(r'\s*\{\s*"answer"\s*:\s*"((?:[^"\\]|\\.)*)', raw)
            answer, cid = None, None
            if m:
                try:
                    answer = json.loads('"' + m.group(1) + '"')
                except json.JSONDecodeError:
                    answer = m.group(1)
        if not isinstance(answer, str):
            answer = None
        if isinstance(cid, str) and cid.strip().isdigit():   # "123" のような数字だけの文字列は整数に直す
            cid = int(cid.strip())
        if not isinstance(cid, int) or isinstance(cid, bool) or cid < 0:
            cid = None
        return answer, cid


    class VLLMGenerator:
        def __init__(self, spec):
            self.spec = spec
            import contextlib, importlib
            # Colab 向けの回避策: Colab の出力は fileno() に対応しないため、vLLM の標準出力の抑制を無効にする
            try:
                m = importlib.import_module("vllm.utils.system_utils")
                if hasattr(m, "suppress_stdout"):
                    m.suppress_stdout = contextlib.nullcontext
            except ImportError:
                pass
            from vllm import LLM, SamplingParams
            from vllm.sampling_params import StructuredOutputsParams
            extra = {"limit_mm_per_prompt": {"image": 0, "video": 0}} if spec["text_only"] else {}
            self.llm = LLM(model=spec["model"], revision=spec["revision"], dtype=spec["dtype"],
                           max_model_len=spec["max_model_len"], gpu_memory_utilization=spec["gpu_memory_utilization"],
                           enforce_eager=spec["enforce_eager"], seed=SEED, **extra)
            self.sampling = dict(max_tokens=spec["max_new_tokens"], seed=SEED, **{k: spec[k] for k in (
                "temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty")})
            self.SamplingParams, self.StructuredOutputsParams = SamplingParams, StructuredOutputsParams

        def generate(self, prompts, schemas):
            # schemas: プロンプトごとの JSON スキーマ
            params = [self.SamplingParams(
                **self.sampling, structured_outputs=self.StructuredOutputsParams(json=s) if self.spec["use_structured_outputs"] else None)
                for s in schemas]
            conversations = [[{"role": "user", "content": p}] for p in prompts]
            outs = self.llm.chat(conversations, params, use_tqdm=True,
                                 chat_template_kwargs={"enable_thinking": self.spec["enable_thinking"]})
            return [o.outputs[0].text for o in outs]


    # 検索とリランクが終わったので、リランカーと BM25 を解放してから vLLM を起動する。
    reranker = None
    bm25 = None
    free_gpu()
    t0 = time.time()
    generator = VLLMGenerator(GENERATOR)
    print("[generator] %s (%.0f s)" % (GENERATOR["model"], time.time() - t0))

else:
    reranker = bm25 = None
    free_gpu()
    print("生成をスキップ")

# %% [cell] v19-teacher-31
if RUN_GENERATION:
    # [step8.1 generation] 編集不要
    PREDICTIONS_PATH = os.path.join(RUN_DIR, "validation_predictions.json")
    # 1バッチ生成するごとに、それまでの回答で提出ファイルを上書きする。中断しても完了分が残る。
    submission = []
    write_json(PREDICTIONS_PATH, submission)   # 前回の実行結果が残らないように最初に空にする
    for start in range(0, len(generation_inputs), GEN_BATCH_SIZE):
        batch = generation_inputs[start:start + GEN_BATCH_SIZE]
        prompts = [answer_prompt(item["question"], item["contexts"]) for item in batch]
        outputs = generator.generate(prompts, [answer_schema(item["contexts"]) for item in batch])
        if len(outputs) != len(batch):
            raise ValueError("生成件数が質問数と一致しない")
        for item, raw in zip(batch, outputs):
            answer, cid = parse_answer(raw)
            submission.append({"q_id": item["q_id"], "answer": answer, "chunk": cid})
        write_json(PREDICTIONS_PATH, submission)
        print("[generation] %d / %d 問を保存した" % (len(submission), len(generation_inputs)))
    print("検証予測:", PREDICTIONS_PATH)

# %% [markdown]
# ## 6. 生成の評価・結果保存
# 文字列だけで機械的に採点します。正解候補が複数ある場合は最大値を採用。

# %% [cell] v19-teacher-33
generation_summary = None
if RUN_GENERATION:
    predictions = {r["q_id"]: r for r in submission}
    if len(predictions) != len(TARGET_QUESTIONS) or len(submission) != len(TARGET_QUESTIONS):
        raise ValueError("予測の件数またはIDが不正")
    generation_rows = []
    for q, item, retrieval in zip(TARGET_QUESTIONS, generation_inputs, retrieval_rows):
        pred = predictions[q["q_id"]]
        chosen = [c for c in item["contexts"] if c["chunk_id"] == pred["chunk"]]
        row = {"q_id": q["q_id"], **answer_scores(pred["answer"], q["answers"]),
               "corpus_covered": retrieval["corpus_covered"],
               "context_answer_hit": retrieval["context_answer_hit"],
               "null_chunk": pred["chunk"] is None,
               "missing_answer": pred["answer"] is None,
               "selected_evidence_answer_hit": answer_hit(chosen, q["answers"]),
               "selected_evidence_title_answer_hit": answer_hit(chosen, q["answers"], q["title"])}
        generation_rows.append(row)
    keys = ["raw_em", "normalized_em", "char_f1", "null_chunk", "missing_answer",
            "selected_evidence_answer_hit", "selected_evidence_title_answer_hit"]
    generation_summary = {
        "all": summarize(generation_rows, keys),
        "corpus_covered": summarize([r for r in generation_rows if r["corpus_covered"]], keys),
        "context_answer_found": summarize([r for r in generation_rows if r["context_answer_hit"]], keys),
    }
    write_json(os.path.join(RUN_DIR, "generation_metrics_per_question.json"), generation_rows)
    print(json.dumps(generation_summary, ensure_ascii=False, indent=2))
summary = {"run_id": RUN_ID, "dataset": COVERED_MANIFEST["dataset"] + " / " + COVERED_MANIFEST["source"], "split": EVAL_SPLIT,
           "sample_sha256": SAMPLE_SHA256, "dataset_revision": JSQUAD_REVISION,
           "corpus_revision": HF_REVISION, "retrieval": retrieval_summary,
           "generation": generation_summary,
           "metric_note": "Validation proxies, not the official competition score"}
write_json(os.path.join(RUN_DIR, "validation_summary.json"), summary)
write_json(os.path.join(RUN_DIR, "prompt_config.json"), {
    "answer_prompt_source": PROMPT_SOURCE,
    "generator": GENERATOR, "seed": SEED, "batch_size": GEN_BATCH_SIZE,
    "run_generation": RUN_GENERATION,
})
print("保存先:", RUN_DIR)
print("比較には同じdataset_revision、corpus_revision、split、sample_sha256を使用してください。")

# %% [cell] v19-teacher-34
# [multihop generation] 選び方ごとに、同じモデルで生成して比べる（件数と割合だけを表示する）
def _mh_generate(inputs):
    preds = []
    for start in range(0, len(inputs), GEN_BATCH_SIZE):
        batch = inputs[start:start + GEN_BATCH_SIZE]
        outputs = generator.generate([answer_prompt(i["question"], i["contexts"]) for i in batch],
                                     [answer_schema(i["contexts"]) for i in batch])
        if len(outputs) != len(batch):
            raise ValueError("生成件数が質問数と一致しない")
        for item, raw in zip(batch, outputs):
            answer, cid = parse_answer(raw)
            preds.append({"q_id": item["q_id"], "answer": answer, "chunk": cid})
    return preds


def _mh_score(inputs, preds, out_dir):
    pm = {p["q_id"]: p for p in preds}
    if "derivations" in TARGET_QUESTIONS[0]:   # hop_v1
        ret = [{"q_id": r["q_id"], "fused_ids": r["fused_ids"], "context_ids": [c["chunk_id"] for c in i["contexts"]]}
               for r, i in zip(retrieval_rows, inputs)]
        hr = hop_retrieval_rows(TARGET_QUESTIONS, ret, get_chunks)
        hg = hop_generation_rows(TARGET_QUESTIONS, pm, hr)
        write_json(os.path.join(out_dir, "hop_retrieval_per_question.json"), hr)
        write_json(os.path.join(out_dir, "hop_generation_per_question.json"), hg)
        rs, gs = summarize_hop_retrieval(hr), summarize_hop_generation(hg)
        write_json(os.path.join(out_dir, "hop_summary.json"), {"retrieval": rs, "generation": gs})
        count = lambda rows, key: sum(bool(r[key]) for r in rows)
        return {"articles_all": rs["all"]["articles_all"],
                "articles_all_compositional": rs.get("compositional", {}).get("articles_all"),
                "answer_in_context": rs["all"]["answer_in_context"],
                "em": count(hg, "em"), "em_yes_no": count(hg, "em_yes_no"),
                "em_comparison": count([r for r in hg if r["type"] == "comparison"], "em"),
                "em_compositional": count([r for r in hg if r["type"] == "compositional"], "em"),
                "em_not_yes_no": count([r for r in hg if not r["yes_no"]], "em")}
    rows = []
    for q, i in zip(TARGET_QUESTIONS, inputs):   # covered319
        pred = pm[q["q_id"]]
        chosen = [c for c in i["contexts"] if c["chunk_id"] == pred["chunk"]]
        rows.append({"q_id": q["q_id"], **answer_scores(pred["answer"], q["answers"]),
                     "context_answer_hit": answer_hit(i["contexts"], q["answers"]),
                     "selected_evidence_answer_hit": answer_hit(chosen, q["answers"])})
    write_json(os.path.join(out_dir, "generation_metrics_per_question.json"), rows)
    return {"normalized_em": sum(bool(r["normalized_em"]) for r in rows),
            "char_f1": round(sum(r["char_f1"] for r in rows) / len(rows), 4),
            "context_answer_hit": sum(bool(r["context_answer_hit"]) for r in rows),
            "selected_evidence_answer_hit": sum(bool(r["selected_evidence_answer_hit"]) for r in rows)}


POLICY_RESULTS = []
if RUN_GENERATION:
    _main_tag = hop_policy_tag(CONTEXT_POLICY)
    for _policy in [CONTEXT_POLICY] + [p for p in GEN_POLICIES if hop_policy_tag(p) != _main_tag]:
        _tag = hop_policy_tag(_policy)
        _dir = os.path.join(RUN_DIR, "policy_" + _tag)
        os.makedirs(_dir, exist_ok=True)
        _inputs = [{"q_id": q["q_id"], "question": q["question"],
                    "contexts": select_hop_contexts(q["question"], RERANKED[q["q_id"]], _policy, HOP2_SCORES.get(q["q_id"]))}
                   for q in TARGET_QUESTIONS]
        _t = time.time()
        _preds = list(submission) if _tag == _main_tag else _mh_generate(_inputs)   # 主の生成はそのまま使う
        write_json(os.path.join(_dir, "validation_predictions.json"), _preds)
        _res = {"policy": _tag, "n": len(_preds), "generation_seconds": round(time.time() - _t),
                **_mh_score(_inputs, _preds, _dir)}
        POLICY_RESULTS.append(_res)
        print("[multihop generation]", json.dumps(_res, ensure_ascii=False))
    write_json(os.path.join(RUN_DIR, "policy_compare.json"),
               {"run_id": RUN_ID, "eval_set": EVAL_SPLIT, "sample_sha256": SAMPLE_SHA256, "model_choice": MODEL_CHOICE,
                "sft_run_id": SFT_RUN_ID, "results": POLICY_RESULTS,
                "metric_note": "Validation proxies, not the official competition score"})
print("POLICY_COMPARE_BEGIN")
for _r in POLICY_RESULTS:
    print(json.dumps(_r, ensure_ascii=False))
print("POLICY_COMPARE_END")

# %% [cell] v19-teacher-35
# [bridge setup] コーパス全体の記事名の索引（初回だけ作り、Drive に保存する）と、リランカーを用意する（編集不要）
import types
_BR = {"__name__": "bridge_retrieval", "article_key": article_key, "norm_text": norm_text, "title_surface": title_surface}
exec(compile('"""Corpus-wide article expansion for multi-article questions (retrieval side only).\n\nhop_v1 showed that the answer string reaches the top-5 contexts for only 44% of the questions, and\nthat picking among the 200 reranked candidates (tools/hop_context.py) gathers the articles but often\nnot the chunk that holds the needed fact. This module reaches articles in the whole corpus instead:\n\n  qtitle  articles whose title appears in the question (comparison questions, first hop)\n  link    articles whose title appears in the top first-stage chunks (title links)\n  answer  the article named by a first answer of the reader (Iter-RetGen idea)\n  llm     the article named by the LLM when asked what to look up next (agentic search,\n          public Q&A #39 / #60: allowed in the retrieval stage)\n  oracle  (evaluation only) the articles of the gold derivations, to measure the ceiling\n\nEvery chunk of a reached article (up to a cap) is scored by the same reranker with the original\nquestion, so first-stage and expanded chunks are comparable; each article contributes its best\n`per_article` chunks. Contexts are passed to the LLM best score first.\n\nRules kept: chunks are read as they are (no edit, no split); the LLM output is used only to choose\nwhat to search, never put into the contexts. Pure Python, prints no text.\n"""\nimport json\nimport re\nimport unicodedata\n\ntry:   # local tests; in Colab these names are already globals (tools/context_selection.py is exec\'d first)\n    from tools.context_selection import article_key, norm_text, title_surface\nexcept ImportError:\n    pass\n\n_NUMERIC = re.compile(r"^[0-9０-９年月日世紀代\\-‐–—~〜.,%％]+$")\n_QUOTES = "「」『』\\"\'“”‘’()（）[]【】"\nBRIDGE_KEYS = ("qtitle", "link", "answer", "llm", "oracle")\nPOLICY_DEFAULT = {"k": 5, "first": 5, "qtitle": 0, "link": 0, "link_from": 2, "answer": 0, "llm": 0, "oracle": 0,\n                  "per_article": 1}\n\n\n# ---------------------------------------------------------------- article index\n\ndef build_article_index(pairs):\n    """pairs: iterable of (chunk_id, title).\n\n    Returns {"chunks": {article_key: sorted chunk ids}, "titles": {article_key: first title seen}}.\n    """\n    chunks, titles = {}, {}\n    for cid, title in pairs:\n        key = article_key(title)\n        chunks.setdefault(key, []).append(int(cid))\n        titles.setdefault(key, title)\n    for ids in chunks.values():\n        ids.sort()\n    return {"chunks": chunks, "titles": titles}\n\n\ndef subject_article(subject, index, matcher):\n    """Article key of a JEMHopQA derivation subject (evaluation only): exact title, else the surface."""\n    key = article_key((subject or "").replace("_", " "))\n    if key in index["chunks"]:\n        return key\n    found = matcher.resolve(subject)\n    return found[0] if found else None\n\n\ndef iter_chunk_titles(paths):\n    """(chunk_id, title) for every line of the chunk files, in file order."""\n    for path in paths:\n        with open(path, encoding="utf-8") as stream:\n            for line in stream:\n                chunk = json.loads(line)\n                yield chunk["chunk_id"], chunk["title"]\n\n\nclass TitleMatcher:\n    """Finds corpus article titles inside a text: longest surface first, a match hides its span.\n\n    titles: {article_key: original title} (one representative title per article). Surfaces shorter\n    than min_chars or made only of digits/date characters are ignored (years are articles too, but\n    they link almost every chunk).\n    """\n\n    def __init__(self, titles, min_chars=2, max_chars=40):\n        self.surfaces = {}\n        for key, title in titles.items():\n            s = title_surface(title)\n            if min_chars <= len(s) <= max_chars and not _NUMERIC.match(s):\n                self.surfaces.setdefault(s, set()).add(key)\n        self.lengths = sorted({len(s) for s in self.surfaces}, reverse=True)\n\n    def find(self, text, limit=None, exclude=()):\n        """Article keys named in text, longest surface first (ties: first position)."""\n        body = norm_text(text)\n        hits = []\n        for n in self.lengths:\n            i = 0\n            while i + n <= len(body):\n                s = body[i:i + n]\n                if "\\0" not in s and s in self.surfaces:\n                    hits.append((n, i, s))\n                    body = body[:i] + "\\0" * n + body[i + n:]\n                    i += n\n                else:\n                    i += 1\n        out = []\n        for _, _, s in sorted(hits, key=lambda h: (-h[0], h[1])):\n            for key in sorted(self.surfaces[s]):\n                if key not in out and key not in exclude:\n                    out.append(key)\n        return out[:limit] if limit is not None else out\n\n    def resolve(self, text, limit=1):\n        """Article keys for a short name (an LLM answer): the exact surface, else names inside it."""\n        s = title_surface(text)\n        if s in self.surfaces:\n            return sorted(self.surfaces[s])[:limit]\n        return self.find(text, limit=limit)\n\n\n# ---------------------------------------------------------------- the LLM bridge\n\ndef bridge_prompt(question, contexts, max_chars=400):\n    """Fixed instruction + retrieved chunks + question only (no examples: public Q&A #43)."""\n    docs = "\\n\\n".join("%s\\n%s" % (c["title"], c["text"][:max_chars]) for c in contexts)\n    return ("次の資料と質問を読んでください。質問に答えるために、次に調べるべき Wikipedia の記事の名前を1つだけ書いてください。"\n            "質問の答えそのものではなく、答えを探すために調べる人物・作品・場所・組織・出来事などの名前を書きます。"\n            "記事の名前だけを出力してください。\\n\\n資料:\\n" + docs + "\\n\\n質問: " + question)\n\n\ndef parse_bridge(raw, max_chars=40):\n    """The name in an LLM output: the JSON \'answer\' if it is JSON, else the first line without quotes."""\n    text = (raw or "").strip()\n    try:\n        payload = json.loads(text)\n        if isinstance(payload, dict) and isinstance(payload.get("answer"), str):\n            text = payload["answer"]\n    except (json.JSONDecodeError, TypeError):\n        pass\n    line = next((l for l in text.splitlines() if l.strip()), "")\n    line = unicodedata.normalize("NFKC", line).strip().strip(_QUOTES).strip()\n    line = re.sub(r"^(記事名|記事|答え|回答)\\s*[:：]\\s*", "", line).strip().strip(_QUOTES).strip()\n    return line[:max_chars]\n\n\n# ---------------------------------------------------------------- policies\n\ndef check_policy(policy):\n    p = {**POLICY_DEFAULT, **(policy or {})}\n    unknown = set(p) - set(POLICY_DEFAULT)\n    if unknown:\n        raise ValueError("unknown policy keys: %s" % sorted(unknown))\n    for key, value in p.items():\n        if type(value) is not int or value < (1 if key in ("k", "link_from", "per_article") else 0):\n            raise ValueError("policy %s must be a non-negative int (k, link_from, per_article >= 1)" % key)\n    if p["first"] > p["k"]:\n        raise ValueError("policy first must be <= k")\n    return p\n\n\ndef policy_tag(policy):\n    p = check_policy(policy)\n    tag = "k%d-f%d" % (p["k"], p["first"])\n    for key, short in (("qtitle", "q"), ("link", "l"), ("answer", "a"), ("llm", "m"), ("oracle", "o")):\n        if p[key]:\n            tag += "-%s%d" % (short, p[key])\n    if p["link"] and p["link_from"] != 2:\n        tag += "f%d" % p["link_from"]\n    if p["per_article"] != 1:\n        tag += "-p%d" % p["per_article"]\n    return tag\n\n\ndef needed_articles(policy, keys_by_kind):\n    """Article keys to expand for a policy, in priority order (kind order of BRIDGE_KEYS)."""\n    p = check_policy(policy)\n    out = []\n    for kind in BRIDGE_KEYS:\n        for key in keys_by_kind.get(kind, [])[:p[kind]]:\n            if key not in out:\n                out.append(key)\n    return out\n\n\ndef assemble(first, expanded, policy, keys_by_kind):\n    """Pick the contexts.\n\n    first:    first-stage chunks in rerank order, dicts with chunk_id, title, text, score.\n    expanded: {article_key: chunks of that article with score, any order}.\n    Order of picking: the top `first` first-stage chunks; then, per article in priority order\n    (needed_articles), its best `per_article` chunks not chosen yet; then the next first-stage chunks\n    until k. Returned best score first (ties: chunk_id).\n    """\n    p = check_policy(policy)\n    chosen, seen = [], set()\n\n    def take(c):\n        if len(chosen) < p["k"] and c["chunk_id"] not in seen:\n            chosen.append(c)\n            seen.add(c["chunk_id"])\n\n    for c in first[:p["first"]]:\n        take(c)\n    for key in needed_articles(p, keys_by_kind):\n        ranked = sorted(expanded.get(key, []), key=lambda c: (-c["score"], c["chunk_id"]))\n        added = 0\n        for c in ranked:\n            if added >= p["per_article"] or len(chosen) >= p["k"]:\n                break\n            if c["chunk_id"] not in seen:\n                take(c)\n                added += 1\n    for c in first[p["first"]:]:\n        take(c)\n    return sorted(chosen, key=lambda c: (-c["score"], c["chunk_id"]))\n\n\nSWEEP_POLICIES = [\n    {"k": 5, "first": 5},\n    {"k": 8, "first": 8},\n    {"k": 8, "first": 5, "qtitle": 3},\n    {"k": 8, "first": 4, "qtitle": 2, "link": 2},\n    {"k": 8, "first": 4, "qtitle": 2, "link": 4, "link_from": 3},\n    {"k": 8, "first": 4, "qtitle": 2, "answer": 2},\n    {"k": 8, "first": 4, "qtitle": 2, "llm": 2},\n    {"k": 8, "first": 4, "qtitle": 2, "answer": 1, "llm": 1},\n    {"k": 10, "first": 4, "qtitle": 2, "link": 2, "answer": 1, "llm": 1},\n    {"k": 10, "first": 4, "qtitle": 2, "link": 2, "answer": 1, "llm": 1, "per_article": 2},\n    {"k": 8, "first": 4, "oracle": 3},\n    {"k": 10, "first": 4, "oracle": 3, "per_article": 2},\n]\nGEN_POLICIES = [\n    {"k": 8, "first": 8},\n    {"k": 8, "first": 5, "qtitle": 3},\n    {"k": 8, "first": 4, "qtitle": 2, "link": 2},\n    {"k": 8, "first": 4, "qtitle": 2, "answer": 1, "llm": 1},\n    {"k": 10, "first": 4, "qtitle": 2, "link": 2, "answer": 1, "llm": 1},\n    {"k": 8, "first": 4, "oracle": 3},\n]\n', "tools/bridge_retrieval.py", "exec"), _BR)
bridge = types.SimpleNamespace(**_BR)
if not RUN_GENERATION:
    raise RuntimeError("このノートブックは v9 の生成が必要。RUN_GENERATION_CHOICE = True のまま実行すること")

ARTICLE_INDEX_PATH = os.path.join(DRIVE_ROOT, "LLM講座最終コンペ_validation", "eval_sets",
                                  "article_index_%s.json" % HF_REVISION[:12])
_t = time.time()
ARTICLE_INDEX, _index_built = None, False
if os.path.isfile(ARTICLE_INDEX_PATH):
    try:   # 別のノートブックが同時に書いている途中などで読めなければ、作り直す
        with open(ARTICLE_INDEX_PATH, encoding="utf-8") as _f:
            ARTICLE_INDEX = json.load(_f)
        if sum(len(v) for v in ARTICLE_INDEX["chunks"].values()) != N_CHUNKS:
            ARTICLE_INDEX = None
    except (ValueError, KeyError):
        ARTICLE_INDEX = None
if ARTICLE_INDEX is None:
    import uuid
    ARTICLE_INDEX = bridge.build_article_index(bridge.iter_chunk_titles([os.path.join(CHUNKS_DIR, f) for f in CHUNK_FILES]))
    _tmp = "%s.%s.tmp" % (ARTICLE_INDEX_PATH, uuid.uuid4().hex)
    with open(_tmp, "w", encoding="utf-8") as _f:
        json.dump(ARTICLE_INDEX, _f, ensure_ascii=False, separators=(",", ":"))
    os.replace(_tmp, ARTICLE_INDEX_PATH)
    _index_built = True
if sum(len(v) for v in ARTICLE_INDEX["chunks"].values()) != N_CHUNKS:
    raise ValueError("記事の索引のチャンク数がコーパスと一致しない: " + ARTICLE_INDEX_PATH)
MATCHER = bridge.TitleMatcher(ARTICLE_INDEX["titles"])
print("[bridge] 記事 %d / 照合に使う記事名 %d / 今回作成: %s（%.0f s）"
      % (len(ARTICLE_INDEX["chunks"]), len(MATCHER.surfaces), _index_built, time.time() - _t))

ARTICLE_CAP = 40     # 1記事から採点するチャンクの上限（記事の先頭から）
FIRST_POOL = 20      # 1段目の上位何件を、足す資料と同じ物差しで採点し直すか
reranker = Reranker({**RERANKER, "batch_size": 32})
_SCORES = {}


def scored(q, chunks):
    # 元の質問でリランクした点数をつける（同じ質問・チャンクは1回だけ計算する）
    need = [c for c in chunks if (q["q_id"], c["chunk_id"]) not in _SCORES]
    if need:
        for c, s in zip(need, reranker.score(q["question"], [c["title"] + "\n" + c["text"] for c in need])):
            _SCORES[(q["q_id"], c["chunk_id"])] = s
    return [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"],
             "score": _SCORES[(q["q_id"], c["chunk_id"])]} for c in chunks]


def expand(q, key):
    return scored(q, get_chunks(ARTICLE_INDEX["chunks"][key][:ARTICLE_CAP]))

# %% [cell] v19-teacher-36
# [v19 policy] 資料8件は [v19 teacher build] で v14 公式と同じ作り方で組む。[bridge llm] では足す記事を前もって採点しない（編集不要）
bridge.SWEEP_POLICIES = []
bridge.GEN_POLICIES = []
print("[v19 policy]", bridge.policy_tag({'k': 8, 'first': 4, 'qtitle': 2, 'link': 2}))

# %% [cell] v19-teacher-37
# [bridge llm] 足す記事を決める: 質問の記事名・記事名リンク・1回目の答え・LLM の「次に調べる記事名」（件数だけを表示する）
from vllm import SamplingParams
_t = time.time()
FIRST = {q["q_id"]: scored(q, RERANKED[q["q_id"]][:FIRST_POOL]) for q in TARGET_QUESTIONS}
FIRST_SECONDS = time.time() - _t

_answers = {p["q_id"]: p["answer"] or "" for p in submission}   # v9 の上位5件での答え（主の生成）
_prompts = [bridge.bridge_prompt(q["question"], RERANKED[q["q_id"]][:3]) for q in TARGET_QUESTIONS]
_t = time.time()
_outs = generator.llm.chat([[{"role": "user", "content": p}] for p in _prompts],
                           SamplingParams(temperature=0.0, max_tokens=48, seed=SEED), use_tqdm=True,
                           chat_template_kwargs={"enable_thinking": False})
BRIDGE_LLM_SECONDS = time.time() - _t

KEYS, BRIDGE_ROWS = {}, []
for q, o in zip(TARGET_QUESTIONS, _outs):
    top = RERANKED[q["q_id"]]
    llm_name = bridge.parse_bridge(o.outputs[0].text)
    k = {"qtitle": MATCHER.find(q["question"], limit=5),
         "link_f2": MATCHER.find("\n".join(c["text"] for c in top[:2]), limit=8,
                                 exclude={article_key(c["title"]) for c in top[:2]}),
         "link_f3": MATCHER.find("\n".join(c["text"] for c in top[:3]), limit=8,
                                 exclude={article_key(c["title"]) for c in top[:3]}),
         "answer": MATCHER.resolve(_answers.get(q["q_id"], "")),
         "llm": MATCHER.resolve(llm_name),
         "oracle": []}
    if "derivations" in q:
        for d in q["derivations"]:
            key = bridge.subject_article(d["subject"], ARTICLE_INDEX, MATCHER)
            if key and key not in k["oracle"]:
                k["oracle"].append(key)
    KEYS[q["q_id"]] = k
    row = {"q_id": q["q_id"], "llm_name": llm_name, **{name: v for name, v in k.items()}}
    if "derivations" in q:
        gold = set(k["oracle"])
        row.update(type=q["type"], llm_is_gold=bool(set(k["llm"]) & gold), answer_is_gold=bool(set(k["answer"]) & gold),
                   qtitle_gold=len(set(k["qtitle"]) & gold), link_gold=len(set(k["link_f3"]) & gold), n_gold=len(gold),
                   oracle_all=len(gold) == len({d["subject"] for d in q["derivations"]}))
    BRIDGE_ROWS.append(row)
write_json(os.path.join(RUN_DIR, "bridge_per_question.json"), BRIDGE_ROWS)


def keys_for(qid, policy):
    p = bridge.check_policy(policy)
    k = KEYS[qid]
    return {"qtitle": k["qtitle"], "link": k["link_f%d" % p["link_from"]], "answer": k["answer"], "llm": k["llm"],
            "oracle": k["oracle"]}


_is_hop = "derivations" in TARGET_QUESTIONS[0]
_policies = [p for p in bridge.SWEEP_POLICIES + bridge.GEN_POLICIES if _is_hop or not bridge.check_policy(p)["oracle"]]
_t = time.time()
EXPANDED = {}
for q in TARGET_QUESTIONS:
    need = []
    for p in _policies:
        for key in bridge.needed_articles(p, keys_for(q["q_id"], p)):
            if key not in need:
                need.append(key)
    EXPANDED[q["q_id"]] = {key: expand(q, key) for key in need}
EXPAND_SECONDS = time.time() - _t

_n = len(TARGET_QUESTIONS)
_bkey_rate = lambda f: round(sum(1 for r in BRIDGE_ROWS if f(r)) / _n, 4)   # colab_hop_eval の _rate とは別の名前にする
BRIDGE_KEYS = {"n": _n, "qtitle_found": _bkey_rate(lambda r: r["qtitle"]), "link_found": _bkey_rate(lambda r: r["link_f3"]),
               "answer_resolved": _bkey_rate(lambda r: r["answer"]), "llm_resolved": _bkey_rate(lambda r: r["llm"]),
               "expanded_articles_mean": round(sum(len(v) for v in EXPANDED.values()) / _n, 2),
               "seconds": {"first_rescore": round(FIRST_SECONDS), "llm": round(BRIDGE_LLM_SECONDS),
                           "expand_rerank": round(EXPAND_SECONDS)}}
if _is_hop:
    for _type in ("all", "comparison", "compositional"):
        _rows = [r for r in BRIDGE_ROWS if _type == "all" or r["type"] == _type]
        if not _rows:
            continue
        BRIDGE_KEYS["gold_" + _type] = {
            "n": len(_rows), "oracle_resolved_all": round(sum(r["oracle_all"] for r in _rows) / len(_rows), 4),
            "llm_is_gold": round(sum(r["llm_is_gold"] for r in _rows) / len(_rows), 4),
            "answer_is_gold": round(sum(r["answer_is_gold"] for r in _rows) / len(_rows), 4),
            "qtitle_gold_mean": round(sum(r["qtitle_gold"] for r in _rows) / len(_rows), 3),
            "link_gold_mean": round(sum(r["link_gold"] for r in _rows) / len(_rows), 3),
            "n_gold_mean": round(sum(r["n_gold"] for r in _rows) / len(_rows), 3)}
write_json(os.path.join(RUN_DIR, "bridge_keys.json"), BRIDGE_KEYS)
print("BRIDGE_KEYS_BEGIN")
print(json.dumps(BRIDGE_KEYS, ensure_ascii=False, indent=1))
print("BRIDGE_KEYS_END")

# %% [cell] v19-teacher-38
# [bridge sweep] 選び方ごとの検索指標（件数と割合だけを表示する）
def bridge_contexts(q, policy):
    return bridge.assemble(FIRST[q["q_id"]], EXPANDED[q["q_id"]], policy, keys_for(q["q_id"], policy))


def _bridge_row(q, ctx):
    r = {"chars": sum(len(c["title"]) + len(c["text"]) for c in ctx), "n_ctx": len(ctx),
         "distinct_articles": len({article_key(c["title"]) for c in ctx})}
    if "derivations" in q:
        hits = _derivation_hits(q, ctx)
        yes_no = hop_norm(q["answers"][0]) in YES_NO
        r.update(type=q["type"], yes_no=yes_no, articles_all=all(t for t, _ in hits), support_all=all(s for _, s in hits),
                 answer_in_context=None if yes_no else answer_hit(ctx, q["answers"]))
    else:
        r.update(answer_in_context=answer_hit(ctx, q["answers"]),
                 title_answer_in_context=answer_hit(ctx, q["answers"], q["title"]))
    return r


def _bmean(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


BRIDGE_SWEEP = []
for _policy in [p for p in bridge.SWEEP_POLICIES if _is_hop or not bridge.check_policy(p)["oracle"]]:
    _rows = [_bridge_row(q, bridge_contexts(q, _policy)) for q in TARGET_QUESTIONS]
    _s = {"policy": bridge.policy_tag(_policy), "n": len(_rows), "chars_mean": round(sum(r["chars"] for r in _rows) / len(_rows)),
          "chars_max": max(r["chars"] for r in _rows), "n_ctx_mean": _bmean(_rows, "n_ctx"),
          "distinct_articles": _bmean(_rows, "distinct_articles"), "answer_in_context": _bmean(_rows, "answer_in_context")}
    if _is_hop:
        for _type in ("comparison", "compositional"):
            _g = [r for r in _rows if r["type"] == _type]
            _s[_type] = {"articles_all": _bmean(_g, "articles_all"), "support_all": _bmean(_g, "support_all"),
                         "answer_in_context": _bmean(_g, "answer_in_context")}
        _s.update(articles_all=_bmean(_rows, "articles_all"), support_all=_bmean(_rows, "support_all"))
    else:
        _s["title_answer_in_context"] = _bmean(_rows, "title_answer_in_context")
    BRIDGE_SWEEP.append(_s)
write_json(os.path.join(RUN_DIR, "bridge_sweep.json"),
           {"run_id": RUN_ID, "eval_set": EVAL_SPLIT, "sample_sha256": SAMPLE_SHA256, "article_cap": ARTICLE_CAP,
            "first_pool": FIRST_POOL, "keys": BRIDGE_KEYS, "sweep": BRIDGE_SWEEP})
print("BRIDGE_SWEEP_BEGIN")
for _s in BRIDGE_SWEEP:
    print(json.dumps(_s, ensure_ascii=False))
print("BRIDGE_SWEEP_END")

# %% [cell] v19-teacher-39
# [v13 links] 2つ目の記事の候補を集め、元の質問で採点し直して並べる（件数だけを表示する。編集不要）
import types
_BL = {"__name__": "bridge_link"}
exec(compile('"""Finding the second article of a chained question by following title links, then re-scoring (retrieval side only).\n\nv12 showed that the paragraph picked inside a reached article is mostly right (the fact chunk ranks first\nfor 80% of the measurable derivations); what fails for compositional questions is reaching the second\narticle at all (all articles present for 0.57 of them). The v11 keys rarely name it: the LLM\'s next\narticle is the gold one for 0.11 of the compositional questions, the first answer for 0.08.\n\nThe second article is usually named in the chunk of the first article that states the first relation\n(e.g. "the director of film A is B"). Here the candidates are the article titles found in\n  * the best chunk (original-question rerank) of each question-title article, and\n  * the top first-stage chunks,\nand each candidate article is ranked by the best reranker score of its first chunks for the original\nquestion ("follow the links, then re-score"). The old "link" key took the candidates in surface-length\norder without re-scoring.\n\nPure Python, prints no text. Chunk text is never edited; only article choice changes.\n"""\n\nLINK_CAND_MAX = 12      # candidate articles per question\nLINK_PER_SOURCE = 8     # titles taken from one source chunk\nRANK_CAP = 20           # first chunks of a candidate article scored to rank it\nFIRST_SOURCES = 3       # top first-stage chunks used as link sources\n\nVARIANTS = (\n    {"name": "cur", "policy": {"k": 8, "first": 4, "qtitle": 2, "answer": 1, "llm": 1}, "link": "none"},   # v11 official\n    {"name": "oldlink_l2", "policy": {"k": 8, "first": 4, "qtitle": 2, "link": 2}, "link": "old"},\n    {"name": "relink_l2", "policy": {"k": 8, "first": 4, "qtitle": 2, "link": 2}, "link": "relink"},\n    {"name": "relink_l1a1", "policy": {"k": 8, "first": 4, "qtitle": 2, "link": 1, "answer": 1}, "link": "relink"},\n    {"name": "relink_l1m1", "policy": {"k": 8, "first": 4, "qtitle": 2, "link": 1, "llm": 1}, "link": "relink"},\n    {"name": "relink_f3l1a1m1", "policy": {"k": 8, "first": 3, "qtitle": 2, "link": 1, "answer": 1, "llm": 1},\n     "link": "relink"},\n)\n\n\ndef link_candidates(sources, matcher, key_of, exclude=(), limit=LINK_CAND_MAX, per_source=LINK_PER_SOURCE):\n    """Article keys named in the source chunks, in source order (a chunk never links to its own article)."""\n    out, skip = [], set(exclude)\n    for c in sources:\n        for key in matcher.find(c["text"], limit=per_source, exclude=skip | {key_of(c["title"])}):\n            if key not in out:\n                out.append(key)\n                if len(out) >= limit:\n                    return out\n    return out\n\n\ndef rank_candidates(cands, best_scores):\n    """Candidates by their best chunk score (higher first); ties keep the discovery order."""\n    pos = {c: i for i, c in enumerate(cands)}\n    return sorted(cands, key=lambda c: (-best_scores.get(c, float("-inf")), pos[c]))\n\n\ndef link_keys(keys, policy_link, relink):\n    """keys_by_kind for bridge.assemble with the link slot taken from the chosen source."""\n    out = dict(keys)\n    out["link"] = {"none": [], "old": keys.get("link", []), "relink": relink}[policy_link]\n    return out\n\n\ndef best_rank(order, gold):\n    """1-based best rank of any gold key in order; None if absent."""\n    found = [i + 1 for i, k in enumerate(order) if k in gold]\n    return min(found) if found else None\n\n\ndef bucket(rank):\n    if rank is None:\n        return "none"\n    if rank <= 2:\n        return str(rank)\n    return "3-5" if rank <= 5 else ">5"\n\n\ndef summarize_links(rows):\n    """rows: per question {\'type\',\'extra_gold\',\'n_cands\',\'in_cands\',\'relink\',\'oldlink\',\'answer\',\'llm\'}.\n\n    extra_gold: the question has a gold article that is not a question-title article (the one to reach).\n    relink / oldlink: best rank of such an article in the ordering; answer / llm: the key names one.\n    """\n    out = {}\n    groups = {"all": rows}\n    for r in rows:\n        groups.setdefault(r["type"], []).append(r)\n    for name, group in sorted(groups.items()):\n        need = [r for r in group if r["extra_gold"]]\n        s = {"n": len(group), "need_second": len(need),\n             "cands_mean": round(sum(r["n_cands"] for r in group) / len(group), 2) if group else None,\n             "in_cands": sum(r["in_cands"] for r in need), "answer_names_it": sum(r["answer"] for r in need),\n             "llm_names_it": sum(r["llm"] for r in need)}\n        for kind in ("relink", "oldlink"):\n            counts = {"1": 0, "2": 0, "3-5": 0, ">5": 0, "none": 0}\n            for r in need:\n                counts[bucket(r[kind])] += 1\n            s["rank_" + kind] = counts\n        out[name] = s\n    return out\n', "tools/bridge_link.py", "exec"), _BL)
blink = types.SimpleNamespace(**_BL)
_t = time.time()
RELINK, LINK_ROWS = {}, []
for q in TARGET_QUESTIONS:
    _qid, _k = q["q_id"], KEYS[q["q_id"]]
    _qkeys = _k["qtitle"][:2]
    # 質問の記事名の記事の最良の段落（関係の答えが書かれていることが多い）と、1段目の上位の段落
    _sources = [max(expand(q, key), key=lambda c: (c["score"], -c["chunk_id"])) for key in _qkeys
                if ARTICLE_INDEX["chunks"].get(key)]
    _sources += FIRST[_qid][:blink.FIRST_SOURCES]
    _cands = blink.link_candidates(_sources, MATCHER, article_key, exclude=set(_qkeys))
    _best = {}
    for _c in _cands:
        _sc = scored(q, get_chunks(ARTICLE_INDEX["chunks"][_c][:blink.RANK_CAP]))
        _best[_c] = max(x["score"] for x in _sc) if _sc else float("-inf")
    RELINK[_qid] = blink.rank_candidates(_cands, _best)
    _row = {"type": q.get("type", "all"), "n_cands": len(_cands)}
    if _is_hop:
        _extra = set(_k["oracle"]) - set(_qkeys)
        _row.update(extra_gold=bool(_extra), in_cands=bool(_extra & set(_cands)),
                    relink=blink.best_rank(RELINK[_qid], _extra), oldlink=blink.best_rank(_k["link_f2"], _extra),
                    answer=bool(set(_k["answer"][:1]) & _extra), llm=bool(set(_k["llm"][:1]) & _extra))
    LINK_ROWS.append(_row)
RELINK_SECONDS = time.time() - _t
_n = len(LINK_ROWS)
V13_LINKS = {"n": _n, "cands_mean": round(sum(r["n_cands"] for r in LINK_ROWS) / _n, 2) if _n else None,
             "relink_nonempty": round(sum(1 for q in TARGET_QUESTIONS if RELINK[q["q_id"]]) / _n, 4) if _n else None,
             "seconds": round(RELINK_SECONDS)}
if _is_hop:
    V13_LINKS["by_type"] = blink.summarize_links(LINK_ROWS)
write_json(os.path.join(RUN_DIR, "v13_links.json"), {"run_id": RUN_ID, "eval_set": EVAL_SPLIT, "links": V13_LINKS})
print("V13_LINKS_BEGIN")
print(json.dumps(V13_LINKS, ensure_ascii=False, indent=1))
print("V13_LINKS_END")


def v13_contexts(q, variant):
    _p = variant["policy"]
    _keys = blink.link_keys(keys_for(q["q_id"], _p), variant["link"], RELINK[q["q_id"]])
    _exp = {key: expand(q, key) for key in bridge.needed_articles(_p, _keys)}
    return bridge.assemble(FIRST[q["q_id"]], _exp, _p, _keys)

# %% [cell] v19-teacher-40
# [v19 teacher build] v14 公式と同じ資料8件（k8-f4-q2-l2、記事名リンク、段落は「記事名＋質問」）を作り、根拠の段落がなければ入れ替えて、教師を保存する（件数と割合だけを表示する。編集不要）
_PARA = {"__name__": "para_select"}
exec(compile('"""Which paragraph of an expanded article to give the reader (retrieval side only).\n\nThe v11 bridge retrieval reaches the right articles (hop_v1: 0.85, 1.0 with the gold articles), but\nthe paragraph holding the needed fact is in the 8 contexts for only about half of the questions, even\nwith the gold articles. Each expanded article contributes its best chunk among its first 40, scored\nby the reranker with the original question. For a compositional question the text is mostly about the\nfirst entity, so inside the second article the fact paragraph may not win.\n\nVariants compared here (all keep the chunk text as is; LLM output is only a search query):\n  orig   reranker(original question)                       -- the v11 official selection\n  title  reranker(article title + " " + question)\n  sub    reranker(sub-query): the LLM writes what to look up in that article (query decomposition,\n         public Q&A rows 12/15/26/40; fixed instruction, no examples: rows 35/44)\n  rrf    reciprocal-rank fusion of orig and sub inside the article\n  cap    40 (current) or 200 first chunks of the article\n\nThe chosen chunk keeps its original-question score for the final ordering of the 8 contexts, so the\norder rule is the one v11 was trained with. Pure Python, prints no text.\n"""\nimport re\nimport unicodedata\n\nMAX_CAP = 200\nRRF_K = 60\nQUERY_KINDS = ("orig", "title", "sub")\nSELECTIONS = ("orig", "title", "sub", "rrf")\nVARIANTS = (\n    {"name": "orig_c40", "query": "orig", "cap": 40},     # v11 official\n    {"name": "orig_c200", "query": "orig", "cap": 200},\n    {"name": "title_c40", "query": "title", "cap": 40},\n    {"name": "sub_c40", "query": "sub", "cap": 40},\n    {"name": "rrf_c40", "query": "rrf", "cap": 40},\n    {"name": "sub_c200", "query": "sub", "cap": 200},\n    {"name": "rrf_c200", "query": "rrf", "cap": 200},\n)\n_QUOTES = "「」『』\\"\'“”‘’()（）[]【】"\n_PREFIX = re.compile(r"^(検索文|検索クエリ|クエリ|答え|回答)\\s*[:：]\\s*")\n\n\ndef subquery_prompt(question, title):\n    """Fixed instruction + article title + question (no examples)."""\n    return ("次の質問に答えるために、Wikipedia の記事「%s」の中から必要な段落を探します。"\n            "この記事で調べるべきことを、短い検索文で1つだけ書いてください。検索文だけを出力してください。"\n            "\\n\\n質問: %s" % (title, question))\n\n\ndef parse_subquery(raw, fallback, max_chars=80):\n    """First non-empty line without quotes or a label; the fallback (the question) if nothing is left."""\n    line = next((l for l in (raw or "").splitlines() if l.strip()), "")\n    line = unicodedata.normalize("NFKC", line).strip().strip(_QUOTES).strip()\n    line = _PREFIX.sub("", line).strip().strip(_QUOTES).strip()\n    return line[:max_chars] if line else fallback\n\n\ndef title_query(title, question):\n    return "%s %s" % (title, question)\n\n\ndef ranks(scores):\n    """1-based rank of each position (higher score first, ties by position)."""\n    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))\n    out = [0] * len(scores)\n    for r, i in enumerate(order, 1):\n        out[i] = r\n    return out\n\n\ndef selection_scores(scores, kind, k=RRF_K):\n    """Selection score per chunk for a selection kind; scores: {query kind: [score per chunk]}."""\n    if kind in QUERY_KINDS:\n        return list(scores[kind])\n    if kind == "rrf":\n        a, b = ranks(scores["orig"]), ranks(scores["sub"])\n        return [1.0 / (k + x) + 1.0 / (k + y) for x, y in zip(a, b)]\n    raise ValueError("unknown selection kind: %r" % kind)\n\n\ndef selection(chunks, scores, kind, cap=None):\n    """Expanded chunks for assemble_sel: score = original-question score (ordering), sel = selection score."""\n    n = len(chunks) if cap is None else min(cap, len(chunks))\n    head = {name: values[:n] for name, values in scores.items()}\n    sel = selection_scores(head, kind)\n    return [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"], "score": head["orig"][i], "sel": sel[i]}\n            for i, c in enumerate(chunks[:n])]\n\n\ndef assemble_sel(bridge, first, expanded, policy, keys_by_kind):\n    """bridge.assemble, except that each article\'s chunks are picked by \'sel\' (default: \'score\').\n\n    The returned contexts are ordered by \'score\' (the original-question reranker score), as in v11.\n    """\n    p = bridge.check_policy(policy)\n    chosen, seen = [], set()\n\n    def take(c):\n        if len(chosen) < p["k"] and c["chunk_id"] not in seen:\n            chosen.append(c)\n            seen.add(c["chunk_id"])\n\n    for c in first[:p["first"]]:\n        take(c)\n    for key in bridge.needed_articles(p, keys_by_kind):\n        ranked = sorted(expanded.get(key, []), key=lambda c: (-c.get("sel", c["score"]), c["chunk_id"]))\n        added = 0\n        for c in ranked:\n            if added >= p["per_article"] or len(chosen) >= p["k"]:\n                break\n            if c["chunk_id"] not in seen:\n                take(c)\n                added += 1\n    for c in first[p["first"]:]:\n        take(c)\n    return sorted(chosen, key=lambda c: (-c["score"], c["chunk_id"]))\n\n\n# ---------------------------------------------------------------- diagnosis (hop_v1, evaluation only)\n\ndef support_positions(objects, texts):\n    """Positions (in article order) of the chunk texts holding any of the objects; both normalized."""\n    objects = [o for o in objects if o]\n    return [i for i, t in enumerate(texts) if any(o in t for o in objects)]\n\n\ndef best_rank(sel, positions):\n    """Best 1-based rank among the support positions scored (inside len(sel)); None if none was scored."""\n    scored = [p for p in positions if p < len(sel)]\n    if not scored:\n        return None\n    r = ranks(sel)\n    return min(r[p] for p in scored)\n\n\ndef bucket(rank):\n    if rank is None:\n        return "none"\n    if rank == 1:\n        return "1"\n    if rank <= 3:\n        return "2-3"\n    if rank <= 10:\n        return "4-10"\n    return ">10"\n\n\ndef summarize_diag(rows):\n    """rows: per derivation {\'type\',\'hop\',\'resolved\',\'n_chunks\',\'support_any\',\'support_in40\',\'support_in200\',\'rank\'}."""\n    out = {}\n    groups = {}\n    for r in rows:\n        for name in ("all", "%s_hop%d" % (r["type"], r["hop"] + 1)):\n            groups.setdefault(name, []).append(r)\n    for name, group in sorted(groups.items()):\n        ok = [r for r in group if r["resolved"]]\n        s = {"n": len(group), "resolved": len(ok), "support_any": sum(r["support_any"] for r in ok),\n             "support_in40": sum(r["support_in40"] for r in ok), "support_in200": sum(r["support_in200"] for r in ok),\n             "chunks_gt40": sum(r["n_chunks"] > 40 for r in ok), "chunks_gt200": sum(r["n_chunks"] > 200 for r in ok)}\n        for kind in SELECTIONS:\n            counts = {"1": 0, "2-3": 0, "4-10": 0, ">10": 0, "none": 0}\n            for r in ok:\n                counts[bucket(r["rank"][kind])] += 1\n            s["rank_" + kind] = counts\n        out[name] = s\n    return out\n', "tools/para_select.py", "exec"), _PARA)
para = types.SimpleNamespace(**_PARA)
V19_BRIDGE_POLICY = {'k': 8, 'first': 4, 'qtitle': 2, 'link': 2}   # v14 公式の BRIDGE_POLICY と同じ
V19_TAG = bridge.policy_tag(V19_BRIDGE_POLICY)
_t = time.time()
V19_DEV_KEYS = {k for q in TARGET_QUESTIONS if q["split"] == "dev" for k in q["gold_keys"]}


def v19_assemble(first, expanded, policy, keys):
    # v14 公式の [v14 bridge] と同じ: 足した記事の中は sel（記事名＋質問）で選び、8件は元の質問の点数の順
    return para.assemble_sel(bridge, first, expanded, policy, keys)


def v19_expanded(q, keys):
    # 足す記事ごとに、先頭 ARTICLE_CAP チャンクを元の質問と「記事名＋質問」で採点する（v14 公式と同じ）
    out = {}
    for key in bridge.needed_articles(V19_BRIDGE_POLICY, keys):
        chunks = expand(q, key)
        scores = {"orig": [c["score"] for c in chunks],
                  "title": reranker.score(para.title_query(title_surface(ARTICLE_INDEX["titles"][key]), q["question"]),
                                          [c["title"] + "\n" + c["text"] for c in chunks]) if chunks else []}
        out[key] = para.selection(chunks, scores, "title")
    return out


TEACHER_ROWS, V19_BUILD_SKIPS = [], Counter()
_n_link, _n_blocked_keys = 0, 0
for q in TARGET_QUESTIONS:
    _blocked = V11_RESERVED | (V19_DEV_KEYS if q["split"] == "train" else set())
    _keys = blink.link_keys(keys_for(q["q_id"], V19_BRIDGE_POLICY), "relink", RELINK[q["q_id"]])
    _n_blocked_keys += sum(k in _blocked for kind in ("qtitle", "link") for k in _keys[kind])
    _keys = {kind: [k for k in v if k not in _blocked] for kind, v in _keys.items()}   # 見せない記事は枠に入れない
    _n_link += bool(_keys["link"])
    _gold = [scored(q, get_chunks(g)) for g in q["gold_groups"]]
    try:
        _ctx, _natural, _inserted = v11.teacher_contexts(q, FIRST[q["q_id"]], v19_expanded(q, _keys), _keys,
                                                         V19_BRIDGE_POLICY, _blocked, _gold, v19_assemble)
    except ValueError:
        V19_BUILD_SKIPS["no_room_for_gold"] += 1
        continue
    TEACHER_ROWS.append(v11.teacher_row(q, _ctx, _natural, _inserted, V19_TAG))
for _row in TEACHER_ROWS:   # 配布チャンクのまま（本文・ID を変えていない）か確かめる
    _now = [{k: c[k] for k in ("chunk_id", "title", "text")} for c in get_chunks([c["chunk_id"] for c in _row["contexts"]])]
    assert _now == _row["contexts"], "配布チャンクとの照合に失敗"

_first_em = {}
if RUN_GENERATION:   # v9 が上位5件で答えたときの正解率（比べるための参考。資料8件には使わない）
    _pred = {p["q_id"]: p["answer"] for p in submission}
    for q in TARGET_QUESTIONS:
        _g = "%s_%s" % (q["source"], q["split"])
        _ok = any(v11.norm(_pred.get(q["q_id"]) or "") == v11.norm(a) for a in q["answers"])
        _first_em.setdefault(_g, [0, 0])
        _first_em[_g][0] += _ok
        _first_em[_g][1] += 1
V19_FIRST_EM = {g: round(a / n, 4) for g, (a, n) in sorted(_first_em.items())}

_nq = len(TARGET_QUESTIONS)
V19_INFO = {"policy": V19_TAG, "para_select": "title", "link_nonempty": round(_n_link / _nq, 4) if _nq else None,
            "blocked_keys_dropped": _n_blocked_keys, "relink": V13_LINKS}
TEACHER_CFG = {"alignment_policy": v11.V11_POLICY, "policy": V19_BRIDGE_POLICY, "policy_tag": V19_TAG,
               "para_select": "title", "sample_sizes": v11.SAMPLE_SIZES, "first_model_sft_run": SFT_RUN_ID,
               "article_cap": ARTICLE_CAP, "first_pool": FIRST_POOL, "pool_version": POOL_MANIFEST["version"],
               "v9_teacher_run": "2611151120", "corpus_revision": HF_REVISION,
               "link": {"cand_max": blink.LINK_CAND_MAX, "per_source": blink.LINK_PER_SOURCE,
                        "rank_cap": blink.RANK_CAP, "first_sources": blink.FIRST_SOURCES},
               "retrieval": {"retrievers": RETRIEVERS, "retriever_top_k": {n: RETRIEVER_TOP_K[n] for n in RETRIEVERS},
                             "rrf_k": RRF_K, "fused_top_k": FUSED_TOP_K, "rerank_candidates": RERANK_CANDIDATES,
                             "reranker": RERANKER["model"] if USE_RERANKER else None}}
TEACHER_DATASET_DIR = os.path.join(RUN_DIR, "v19_dataset")
_summary = v11.save_v11_teacher(TEACHER_DATASET_DIR, TEACHER_ROWS, TEACHER_CFG,
                                {"reserved_eval_keys": sorted(V11_RESERVED), "question_counts": V11_QUESTION_COUNTS,
                                 "candidate_skips": V11_CAND_SKIPS, "sample_skips": V11_SAMPLE_SKIPS,
                                 "build_skips": dict(V19_BUILD_SKIPS), "first_answer_em_k5": V19_FIRST_EM,
                                 "v19": V19_INFO, "env": ENV})
v11.load_v11_teacher_rows(TEACHER_DATASET_DIR, TEACHER_CFG)   # 保存したものを読み直して検査する
TEACHER_REPORT = {"run_id": RUN_ID, "dataset_dir": TEACHER_DATASET_DIR, "policy": V19_TAG, "files": _summary["files"],
                  "source_counts": _summary["source_counts"], "stats": _summary["stats"],
                  "question_counts": V11_QUESTION_COUNTS, "skips": {**V11_CAND_SKIPS, **V11_SAMPLE_SKIPS, **V19_BUILD_SKIPS},
                  "first_answer_em_k5": V19_FIRST_EM, "v19": V19_INFO,
                  "build_seconds": round(time.time() - _t), "retrieval_seconds": round(RETRIEVAL_SECONDS),
                  "gpu": ENV.get("gpu"), "human_reviewed": False}
write_json(os.path.join(RUN_DIR, "teacher_build_report.json"), TEACHER_REPORT)
print("TEACHER_REPORT_BEGIN")
print(json.dumps(TEACHER_REPORT, ensure_ascii=False, indent=1))
print("TEACHER_REPORT_END")
