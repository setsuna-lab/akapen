---
name: akapen
description: Score Japanese text for AI-ness (0-100, higher is more human) with a local ONNX model (setsuna-lab/akapen), measure semantic similarity before/after edits, diagnose per-chunk AI hotspots, and iteratively rewrite stiff AI-like Japanese into natural human prose. Use when the user asks to check whether Japanese text sounds like AI, humanize/naturalize Japanese drafts (blog posts, emails, essays, reports, whitepapers, tech articles), or polish AI-generated Japanese with objective scoring.
---

# 日本語推敲スキル

## 採点と診断

パソコンで動作する日本語判定モデルで0点～100点まで採点や、オリジナル日本語の意味を守って自然な日本語に書き換えることができます。初回のみキャッシュを保存しますが、採点文は外部に外出しません。コードや表・引用等の地文についてマスク指定で評価することも、長文で段落ごとの点数を表示するには、チャンク表示を使用できます。

```bash
uv run <skill-dir>/scripts/akapen.py --file draft.md --mask-quotes --chunks --json
```

点数80点以下の場合、推敲ガイドを参照し、内部回路の診断結果と検出されたくせに絞って修正します。１文地雷型では全体のトーンを変更しないように上位の１文、2文のみ修正し、口語トッピング型では表層の口語足しをやめ、普通漢字に戻し、文をつなぐ２文従属節、中心の漢字熟語の繰り返しを行います。英語調他動詞、要約指示詞、文頭接続詞、末尾20%助動詞集中は自動詞や和語表現へほぐし前文の具体名詞で繋ぎ見出しのくせを個別にチェックします。

> **実行環境・診断フィールド・判定基準リファレンス（[references/style-guide.md](references/style-guide.md) 参照）**
> - モデル: ローカル ONNX（`setsuna-lab/akapen`・`v2026.12.03.2`・初回のみ Hugging Face から約 406 MB を自動キャッシュ、1,024 トークン窓・12 次元内部回路 `diag` 対応、`uv` がなければ `python3`＋`onnxruntime tokenizers huggingface_hub numpy` で動作）
> - `failure_mode == "pinpoint_landmine"`: `worst_sent_index` / `sentence_impacts` 上位の 1〜2 文のみ集中修正
> - `failure_mode == "colloquial_camouflage"`: 表層の口語足しをやめ、通常の漢字＋従属節結合＋中心熟語反復（`kanji_repeat_pct` 15〜22%目安）
> - `notation_vocab_l00 < -0.8`: ひらがな開き過多（漢字 22% 以下）・丸括弧 `（〜）`・AI 偏重チャンク
> - `local_phrasing_dla < -0.9`: `〜は、`・`〜し、`・擬似分裂文（`〜のは〜です`）・細切れ短文
> - `global_rhythm_dla < -1.5` / `sem_step_cv < 0.145`: 見出し乖離や等速説明（具体例で 2 文掘り下げる）
> - `order_state == "rigid_template"`（`order_prob >= 0.82`）/ `discourse_slot_delta < -0.8`: 前置きや総括オチを削り具体事実で閉じる
> - 深層 `issues`: `英語的スル型・無生物他動` / `要約指示詞・接続ロック` / `文頭接続詞が多い` / `翻訳語「〜的」が多い` / `結び20%への助動詞集中`
> - 合格ライン: `score >= 80.0` かつ `semantic_similarity >= 50`（目標 65〜80% 以上）かつ `commas > 0`（0点張り付きでも `mean_logit` / `smooth_score` / `delta_logit` が上昇していれば改善、`--check-headings` で見出しも個別点検）

## 書き直しと底上げ

長文の記事で、段落ずつの単独ベスト案をつなぎ合わせていくのはあまりうまくいかないです。文脈同士の相性で点数の伸びの妨げとなります。ほかの段落固定で1段落ずつの複数案を差し替え、全文点数が最も高くなる1段落を選択する手順を１〜２周回すと、意味一致率を保ちつつ８０点以上に持っていくことが可能です。

```bash
uv run <skill-dir>/scripts/akapen.py --orig orig.md --file edited.md --mask-quotes --chunks --json
```

文章全体の点数が80点を超えているにもかかわらず、中に40〜50点台の弱い段落があると点数伸びが止まってしまいます。各段落の単独採点を行い、最弱段落だけを複数の切り口で作り直して差し替えることで、文章の点数をグッと伸ばすことが可能です。その他、ハウツー調の一般論は頭打ちになりやすいので、データや観察に基づいた事実ベースの書き方に視点を変えるとより伸びやすくなります。

地の文採点します。AIの悪例、実例のテキストは引用ブロックでお願いします。高得点の表記ゆれや全角半角数字の統一は完璧に手動で整えると点数が激しく下がりますので触らないでください。誤字、意味反転等があるものは手動で繕わず棄却し、他の候補をみます。

## 制約と報告

※念のためですが、・読点の数は残したままリズムや構文を整えたものが基本です。・読点をすべて抜きで点数を上げようとするような行為は評価対象外とさせていただきます。・110字未満の短い文章は点数安定性の為厳しく見ますので、前後の文脈も含めて判定します。・報告時は書き換え前の点数・後の点数、意味の一致率、外したくせを簡潔に、判定のみの際は書き換え押し付けず点数・くせ・改善策のみを伝えます。

> **スクリプトの主なオプション**

| オプション | 用途 |
| :--- | :--- |
| `--text <str>` / `--file <path>` | 採点対象の文章（省略時は標準入力） |
| `--orig-text <str>` / `--orig <path>` | 比較元の文章（`semantic_similarity` と `edit_ratio` を計算） |
| `--mask-quotes` | YAML frontmatter・コード／Mermaid・表・`> ` 引用・`` `...` `` を除外して地の文のみ採点 |
| `--chunks` | 1024 トークン窓ごとのチャンク別スコアと AI 寄与上位トークンを出力 |
| `--check-headings` | Markdown の各見出しの AI 表現と直後本文の立ち上がりスコアを診断 |
| `--json` | 構造化 JSON で出力（エージェントからの利用時に推奨） |
| `--model-dir <path>` | ローカルのモデルディレクトリを直接指定（オフライン検証用） |
| `--repo <id>` | Hugging Face リポジトリ ID（既定：`setsuna-lab/akapen`） |
