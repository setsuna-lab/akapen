---
name: akapen
description: Score Japanese text for AI-ness (0-100, higher is more human) with a local ONNX model (setsuna-lab/akapen), measure semantic similarity before/after edits, and iteratively rewrite stiff AI-like Japanese into natural human prose. Use when the user asks to check whether Japanese text sounds like AI, humanize/naturalize Japanese drafts (blog posts, emails, essays, reports, tech articles), or polish AI-generated Japanese with objective scoring.
---

# Setsuna AI赤ペン (`akapen`)

ローカルの ONNX 判定モデル（`setsuna-lab/akapen`）を使って日本語の文章を **0〜100 点（80 点以上＝人間らしいクリア水準）** で採点し、意味の一致率を保ちながら自然な日本語へ推敲するスキルです。

## 基本ワークフロー

1. **初回採点＆文体診断**
   - 対象テキストを `scripts/akapen.py` に渡して、現在の点数（`score`）と検出された AI のくせ（`issues`）を確認する。
   - 初回実行時のみ Hugging Face からモデル（約 404 MB）がローカルキャッシュに自動保存される。文章は外部へ送信されない。
   - 最新モデル（`v2026.11.29.1`）は表層の言い回しだけでなく、**冒頭・結びの談話位置や文順序のテンプレート性**も見て判定するため、語句の言い換えだけでなく構成・流れから直すのが効果的。
   ```bash
   uv run <skill-dir>/scripts/akapen.py --file draft.txt --json
   ```
   （短いテキストは `--text "..."` でも可。`uv` がない環境では `python3`＋`onnxruntime tokenizers huggingface_hub numpy` で実行可能。）

2. **推敲ガイドを参照して書き直す**
   - スコアが 80 点未満、またはユーザーから自然な日本語への推敲を求められた場合は、[references/style-guide.md](references/style-guide.md) を読み、検出された `issues` を中心に書き直す。
   - **禁止事項（チート回避）**：読点（`、`）を全部抜くだけで点数を稼ぐのは禁止。自然な読点を残したまま、構文・文の長さ・語調を直して 80 点以上を目指す。
   - **制約**：110 字未満の短文はモデルの点数が安定しないため、必要に応じて前後の文脈を含めて判定する。

3. **元の文章と比較して再採点（自律ループ）**
   - 書き換え案を `--orig` と `--file`（または `--orig-text` / `--text`）で比較採点する。
   ```bash
   uv run <skill-dir>/scripts/akapen.py --orig orig.txt --file edited.txt --json
   ```
   - 合格ライン：**`score >= 80.0`** かつ **`semantic_similarity >= 50`（できれば 65% 以上）** かつ **`commas > 0`（自然な読点あり）**。
   - 届かない場合は `issues` と [references/style-guide.md](references/style-guide.md) を見直し、最大 3〜4 回まで推敲→再採点を繰り返す。

4. **ユーザーへの報告**
   - 書き換え前後の点数（例：`0点 → 94点`）、意味の一致率（例：`82%`）、直したポイント（どのAIのくせを外したか）を簡潔に添えて最終案を提示する。
   - 判定だけを求められた場合は、書き換えを押し付けず点数・検出されたくせ・改善の方向性のみを伝える。

## スクリプトの主なオプション

| オプション | 用途 |
| :--- | :--- |
| `--text <str>` / `--file <path>` | 採点対象の文章（省略時は標準入力） |
| `--orig-text <str>` / `--orig <path>` | 比較元の文章（指定すると `semantic_similarity` と `edit_ratio` を計算） |
| `--json` | 構造化 JSON で出力（エージェントからの利用時に推奨） |
| `--model-dir <path>` | ローカルのモデルディレクトリを直接指定（オフライン検証用） |
| `--repo <id>` | Hugging Face リポジトリ ID（既定：`setsuna-lab/akapen`） |
