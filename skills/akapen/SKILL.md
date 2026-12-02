---
name: akapen
description: Score Japanese text for AI-ness (0-100, higher is more human) with a local ONNX model (setsuna-lab/akapen), measure semantic similarity before/after edits, diagnose per-chunk AI hotspots, and iteratively rewrite stiff AI-like Japanese into natural human prose. Use when the user asks to check whether Japanese text sounds like AI, humanize/naturalize Japanese drafts (blog posts, emails, essays, reports, whitepapers, tech articles), or polish AI-generated Japanese with objective scoring.
---

# Setsuna AI赤ペン (`akapen`)

ローカルの ONNX 判定モデル（`setsuna-lab/akapen`）を使って日本語の文章を **0〜100 点（80 点以上＝人間らしいクリア水準）** で採点し、意味の一致率を保ちながら自然な日本語へ推敲するスキルです。

## 基本ワークフロー

1. **初回採点＆チャンク別急所診断**
   - 対象テキストを `scripts/akapen.py` に渡して、現在の点数（`score`）・最弱チャンク（`worst_chunk`）・AI寄与トークン（`top_ai_tokens`）・検出されたくせ（`issues`）を確認する。
   - 初回実行時のみ Hugging Face からモデル（約 404 MB）がローカルキャッシュに自動保存される。文章は外部へ送信されない。
   - コードブロック・表・引用（`> `）・インライン引用（`` `...` ``）を含む Markdown 記事で地の文だけを採点したいときは **`--mask-quotes`** を付ける。長文で段落ごとのスコアを見たいときは **`--chunks`** を付ける。
   ```bash
   uv run <skill-dir>/scripts/akapen.py --file draft.md --mask-quotes --chunks --json
   ```
   （短いテキストは `--text "..."` でも可。`uv` がない環境では `python3`＋`onnxruntime tokenizers huggingface_hub numpy` で実行可能。）

2. **推敲ガイドを参照して骨格・文体から書き直す**
   - スコアが 80 点未満、またはユーザーから自然な日本語への推敲を求められた場合は、[references/style-guide.md](references/style-guide.md) を読み、検出された `issues` と低スコアチャンクを中心に書き直す。
   - 最新モデル（`v2026.12.03.1`・長文脈 1,024 トークン窓対応・敵対的書き換え＆読点抜きチート耐性強化）は表層の決まり文句だけでなく、**冒頭・結びの談話位置、記事全体の構成パターン、文順序の硬直性、案内板の予告文（「続く第2章では〜」）や各章振り返りまとめ（過剰明示）、擬似分裂文（「〜のは、〜です」「〜したのが〜です」）、均等な短文並列（45〜60字の `〜です。〜ます。` 連打）、丸括弧注釈の連発、見出しのAIキャッチコピー調（「〜の罠」「〜の壁」「逆説1：〜」「今日から使える5つのルール」等）、ハウツー助言調・教科書調の硬すぎる `です・ます` や逆に作られた過剰口語（`〜なんですよね`）** まで判定する。表層を剥がして露出した深層の癖を段階的にほぐすのが効果的。
   - 長文の Markdown 記事では本文全体の高得点に見出しのAIっぽさが隠れやすいため、**`--check-headings`** で各見出しのクセと直後段落の立ち上がりスコアも個別に点検する。
   - **禁止事項（チート回避）**：読点（`、`）を全部抜くだけで点数を稼ぐのは禁止。自然な読点を残したまま、構文・文の長さ・語調を直して 80 点以上を目指す。
   - **制約**：110 字未満の短文はモデルの点数が安定しないため、必要に応じて前後の文脈を含めて判定する。

3. **元の文章と比較して再採点（自律フィードバック・ループ）**
   - 書き換え案を `--orig` と `--file`（または `--orig-text` / `--text`）で比較採点する。
   ```bash
   uv run <skill-dir>/scripts/akapen.py --orig orig.md --file edited.md --mask-quotes --chunks --json
   ```
   - 合格ライン：**`score >= 80.0`** かつ **`semantic_similarity >= 50`（できれば 65〜80% 以上）** かつ **`commas > 0`（自然な読点あり）**。
   - **0点張り付き時の見方（重要）**：`score` が 0.0 点のままでも、**`mean_logit`（および `smooth_score`・`delta_logit`）がプラス方向へ動いていれば改善している**。`sentence_impacts`（削除時に logit が大きく改善する文）と `top_ai_tokens` を見て、最も足を引っ張っている文から優先的に骨格・語調を崩すこと。
   - 長文で一部チャンクだけが足を引っ張っている場合は、`worst_chunk` の急所トークンと案内板文・見出し直後の導入・末尾の `ただ` 留保を重点的に直して再採点する。

4. **ユーザーへの報告**
   - 書き換え前後の点数（例：`0点 → 96点`）、意味の一致率（例：`85%`）、直したポイント（どのAIのくせを外したか）を簡潔に添えて最終案を提示する。
   - 判定だけを求められた場合は、書き換えを押し付けず点数・検出されたくせ・改善の方向性のみを伝える。

## スクリプトの主なオプション

| オプション | 用途 |
| :--- | :--- |
| `--text <str>` / `--file <path>` | 採点対象の文章（省略時は標準入力） |
| `--orig-text <str>` / `--orig <path>` | 比較元の文章（指定すると `semantic_similarity` と `edit_ratio` を計算） |
| `--mask-quotes` | Markdown のコード／Mermaid・表・`> ` 引用・`` `...` `` を除外し、地の文のみを採点 |
| `--chunks` | 1024トークン窓ごとのチャンク別スコアとAI寄与上位トークンを出力 |
| `--check-headings` | Markdown の各見出しのAI表現チェックと、見出し＋直後本文の立ち上がりスコアを診断 |
| `--json` | 構造化 JSON で出力（エージェントからの利用時に推奨） |
| `--model-dir <path>` | ローカルのモデルディレクトリを直接指定（オフライン検証用） |
| `--repo <id>` | Hugging Face リポジトリ ID（既定：`setsuna-lab/akapen`） |
