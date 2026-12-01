# LLM講座2 2026 最終課題コンペティション提出コード（`2611261718_v26` / スコア `0.76578`）

最終提出（`2611261718_v26`, 公式スコア **0.76578**, 無料 Colab Tesla T4 Step 1〜8 約 83 分完走）に用いた**検索・推論コード**および**学習用コード**一式です。

## 構成

### 1. 検索・推論コード（`inference/`）
- `inference/rag_sft_v26_dual_reranker_official.ipynb`
  - 4 方式ハイブリッド検索（BM25 + Ruri + BGE-M3 + Qwen3-Embedding の RRF 統合）
  - 検索専用 Query-Planner 0.8B（`planner_2611241823`、Step 6.2 前に独立サブプロセス実行で VRAM を完全解放）による 2 段目記事・クエリ予測
  - `cl-nagoya/ruri-v3-reranker-310m`（0.60）＋ `BAAI/bge-reranker-v2-m3`（0.40）の 2 方式逐次 z-score リランク
  - 回答生成モデル `reader_v19dpo_5050`（Step 6.2 / 7.2 / 8.1 は配布コード無改変）

### 2. 学習用コード（`training/`）
すべて Google Colab 上で実行する自己完結型スクリプト（`training/runner.ipynb` から順次実行）。

| 順序 | ファイル | 役割 |
|---|---|---|
| 00 | `training/runner.ipynb` | Colab バッチ実行ランナー |
| 01 | `training/01_v19_teacher_data.py` | 系統 A 回答生成モデル（`v19`）用 検索整合教師データ構築（2,856 件） |
| 02 | `training/02_v19_reader_lora_sft.py` | 系統 A 回答生成モデル（`v19`）LoRA SFT |
| 03 | `training/03_pool_v2_build.py` | 許可データセット 5 種＋配布コーパス照合・マルチホップ機械合成（`hop2` / `comp2`） |
| 04 | `training/04_reader_ext_teacher_data.py` | 系統 B 拡張 SFT（3,312 件）・DPO プール（1,221 件）構築 |
| 05 | `training/05_reader_full_sft.py` | 系統 B 言語層 Full SFT（2 epochs） |
| 06 | `training/06_dpo_pairs_collect.py` | On-policy 誤答収集による DPO 選好ペア構築（693 件） |
| 07 | `training/07_reader_dpo_train.py` | 系統 B（`v23_dpo`）LoRA DPO + NLL 学習 |
| 08 | `training/08_planner_teacher_data.py` | 検索専用 Query-Planner 用データ構築（4,433 件） |
| 09 | `training/09_planner_lora_sft.py` | 検索専用 Query-Planner（`planner_2611241823`）LoRA SFT |
| 10 | `training/10_model_merge_v19dpo_5050.py` | `v19` と `v23_dpo` の 50:50 線形重み平均マージ（`reader_v19dpo_5050`）およびローカル評価 |

## Hugging Face アップロード済みモデル
- **回答生成モデル（`reader_v19dpo_5050`）**: https://huggingface.co/yamazaking/llm2026-v26-reader-v19dpo-5050
- **検索専用 Query-Planner（`planner_2611241823`）**: https://huggingface.co/yamazaking/llm2026-v26-planner-2611241823

## ライセンス・出典
- ベースモデル: `Qwen/Qwen3.5-0.8B` (Apache-2.0) および公式指定エンコーダ／リランカー群
- 学習データ出典（すべて公式許可データセットのみ使用・本リポジトリにデータ本体は含まない）:
  - NIILC QA (https://github.com/mynlp/niilc-qa) — CC BY-SA 4.0
  - cl-nagoya/auto-wiki-qa (https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa) — CC BY-SA 4.0
  - JaQuAD (https://github.com/SkelterLabsInc/JaQuAD) — **CC BY-SA 3.0 Unported** (https://creativecommons.org/licenses/by-sa/3.0/)
  - JSQuAD / JGLUE (https://github.com/yahoojapan/JGLUE) — CC BY-SA 4.0
  - JEMHopQA (https://github.com/aiishii/JEMHopQA) — CC BY-SA 4.0
  - 配布 Wikipedia チャンク集合 (`bumbuboon/llm-course-final-2026`) — CC BY-SA 4.0
