# Setsuna AI赤ペン Skill (`setsuna-lab/akapen`)

日本語の文章が「人間らしいか・AIっぽいか」をローカル ONNX モデル（[setsuna-lab/akapen](https://huggingface.co/setsuna-lab/akapen)）で **0〜100 点** 採点し、書き換え前後の**意味の一致率**を測りながら自然な日本語へ推敲するための Agent Skill / Antigravity・Claude Code プラグインです。

- **Web版（ブラウザ完結）**: https://akapen.setsuna-lab.com
- **モデル（Hugging Face）**: https://huggingface.co/setsuna-lab/akapen

## インストール

### Google Antigravity

```bash
agy plugin install https://github.com/setsuna-lab/akapen
```

### Agent Skills CLI（Claude Code / Codex / Cursor / Antigravity など）

```bash
npx skills add setsuna-lab/akapen
```

### Claude Code Plugin Marketplace

Claude Code 内で以下を実行します：

```text
/plugin marketplace add setsuna-lab/akapen
/plugin install akapen@setsuna-lab
```

## できること

1. **ローカル採点・チャンク別急所＆文体診断（完全オフライン推論）**
   - 初回実行時に Hugging Face から 16-bit ONNX モデル（約 404 MB、`v2026.11.29.1`）を自動キャッシュし、文章は外部サーバーへ一切送信しません。
   - `0〜100点` のスコアと 320 トークン窓ごとの最弱チャンク・AI寄与トークンに加え、文の長さの揃いすぎ・主題「〜は、」・強調対比・案内板の予告文・丸括弧補足・箇条書き構造・Claude/GPT/Gemini 特有の口ぐせ・冒頭や結びの論理テンプレートを検出します。
   - `--mask-quotes` で Markdown のコードブロック・表・引用（`> `）・インライン引用（`` `...` ``）を除外して地の文だけを採点できます。
2. **意味を保った自律推敲ループ**
   - 書き換え前後を比較し、**意味の一致率（コサイン類似度）50% 以上**・**自然な読点**を保ったまま **80 点以上**になるまで推敲と再採点を回せます。

## CLI の直接実行

`uv` が入っていれば環境構築なしでそのまま動きます（初回のみモデルをダウンロードします）：

```bash
uv run skills/akapen/scripts/akapen.py --text "現代のビジネス環境において、生成AIの導入は単なる業務効率化にとどまらず、意思決定の質そのものを高める重要な転換点となっています。"
```

書き換え前後の比較（Markdown 記事で引用・表・コードブロックをマスクし、チャンク別内訳も確認する場合）：

```bash
uv run skills/akapen/scripts/akapen.py --orig orig.md --file edited.md --mask-quotes --chunks --json
```

## ライセンス

MIT License（モデル本体の詳細および学習データ出典は [Hugging Face Model Card](https://huggingface.co/setsuna-lab/akapen) をご参照ください）
