---
name: akapen
description: Score Japanese text for AI-ness (0-100, higher is more human) with a local ONNX model (setsuna-lab/akapen), measure semantic similarity before/after edits, diagnose per-chunk AI hotspots, and iteratively rewrite stiff AI-like Japanese into natural human prose. Use when the user asks to check whether Japanese text sounds like AI, humanize/naturalize Japanese drafts (blog posts, emails, essays, reports, whitepapers, tech articles), or polish AI-generated Japanese with objective scoring.
---

# Setsuna AI赤ペン (`akapen`)

ローカルの ONNX 判定モデル（`setsuna-lab/akapen`）を使って日本語の文章を **0〜100 点（80 点以上＝人間らしいクリア水準）** で採点し、意味の一致率を保ちながら自然な日本語へ推敲するスキルです。

## 基本ワークフロー

1. **初回採点・内部回路X線＆チャンク別急所診断**
   - 対象テキストを `scripts/akapen.py` に渡して、現在の点数（`score`）・**内部回路4軸＆減点タイプ診断（`diagnosis`）**・最弱チャンク（`worst_chunk`）・AI寄与トークン（`top_ai_tokens`）・検出されたくせ（`issues`）を確認する。
   - 初回実行時のみ Hugging Face からモデル（約 406 MB）がローカルキャッシュに自動保存される。文章は外部へ送信されない。
   - コードブロック・表・引用（`> `）・インライン引用（`` `...` ``）を含む Markdown 記事で地の文だけを採点したいときは **`--mask-quotes`** を付ける。長文で段落ごとのスコアを見たいときは **`--chunks`** を付ける。
   ```bash
   uv run <skill-dir>/scripts/akapen.py --file draft.md --mask-quotes --chunks --json
   ```
   （短いテキストは `--text "..."` でも可。`uv` がない環境では `python3`＋`onnxruntime tokenizers huggingface_hub numpy` で実行可能。）

2. **内部診断（`diagnosis`）と推敲ガイドに基づきピンポイントまたは骨格から書き直す**
   - スコアが 80 点未満、またはユーザーから自然な日本語への推敲を求められた場合は、[references/style-guide.md](references/style-guide.md) を読み、`diagnosis` と `issues` に従って直す箇所を決める：
     - **`failure_mode == "pinpoint_landmine"`（1文地雷型）**：全体のトーンは既に自然なので、全文を崩さず `worst_sent_index` や `sentence_impacts` 上位の 1〜2 文だけを集中修正する。
     - **`failure_mode == "colloquial_camouflage"`（口語トッピング型）**：語尾だけ口語（`〜んだよね`・`。でも`・`\nあと`）にしても土台の構文・意味歩幅がAIのまま。表層の口語足しをやめ、ひらがなに開きすぎた語を通常の漢字へ戻し、2文を従属節で結合し、中心漢字熟語を言い換えずに繰り返す（`kanji_repeat_pct` 15〜22%目安）。
     - **`axes` / `positions` / `flow` の見方**：
       - `notation_vocab_l00 < -0.8`：ひらがな開き過多（漢字22%以下）・AI偏重チャンク・丸括弧 `（〜）` が原因。
       - `local_phrasing_dla < -0.9`：`〜は、`・`〜し、`・擬似分裂文（`〜のは〜です`）・細切れ短文が原因。
       - `global_rhythm_dla < -1.5` または `sem_step_cv < 0.145`：見出しと本文の乖離や、毎文おなじ意味歩幅で進む等速説明が原因。具体例で2文掘り下げてから次へ進む緩急をつける。
       - `order_state == "rigid_template"`（`order_prob >= 0.82`）または `discourse_slot_delta < -0.8`：「導入→展開→回収オチ」の出来すぎた起承転結や、最弱位置（`weakest_position`: `opening` / `middle` / `closing`）が原因。1文目の前置きや最終文の総括・感情オチを削り、具体的な事実のまま終える。
   - 最新モデル（`v2026.12.03.2`・長文脈 1,024 トークン窓・12次元内部回路 `diag` 出力対応）は表層だけでなく談話位置・文順レール・見出し整合回路まで判定するため、`diagnosis.prescription` に沿って段階的にほぐすのが最短ルート。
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
