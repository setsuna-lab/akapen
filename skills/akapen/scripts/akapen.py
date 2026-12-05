#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "onnxruntime>=1.18.0",
#   "tokenizers>=0.19.0",
#   "huggingface_hub>=0.24.0",
#   "numpy>=1.26.0",
# ]
# ///
"""Setsuna AI赤ペン CLI (v1.5.0) — 日本語AI判定（0〜100点）・意味の一致率・内部回路4軸＆言語学診断。"""

import argparse
import collections
import json
import math
import os
import re
import sys

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

DEFAULT_REPO = "setsuna-lab/akapen"
MAX_CHUNK = 1024
CLEAR_PT = 80.0
MIN_LEN = 110

AI_BUCKETS = [
    ("主題・枠組み", re.compile(r"(?:こと|もの|の|点|習慣|存在|日々|時間)は、|というのは、|[一-龥]{2}においては?、|においては?、|のは、?[^。]{2,34}(?:です|ます|だ|である)[。！？]")),
    ("強調・対比", re.compile(r"単なる(?!.*ということ)[^。、]{1,14}(?:にとどまらず|の枠を超え|の域を超え)|ではなく、|だけでなく、|である反面、|特筆すべきは?|にほかなりません|を物語っています|正体として浮かび上がる|絶妙なハーモニー|感動体験|必見の一作")),
    ("案内板・予告", re.compile(r"(?:続く|ここからの|後半の)第\d+章|本稿では[^。]{0,30}(?:解説し|見ていき|たどって)|この記事では[^。]{0,30}解説し|土台になっているのが|特徴が(?:もう)?[0-9０-９一二三四五]+つあり")),
    ("英語的スル型・無生物他動", re.compile(r"を可能に(?:す|し|でき)|をもたら(?:す|し)|を引き起こ(?:す|し)|(?:影響|効果|変化|印象|機会|価値)を与え|を実現(?:す|し)|を高め(?:る|て|ます)|を向上させ")),
    ("要約指示詞・接続ロック", re.compile(r"(?:こうした|このような|これらの)[一-龥ァ-ヶ]{2,6}|一方で、[^。]{0,40}(?:もあり|があ|も存在)|ため、[^。]{0,40}(?:必要があ|べき|重要)|ことで、[^。]{0,40}(?:でき|され|られ)")),
    ("硬いつなぎ", re.compile(r"(?:また|さらに|あわせて|一方で|なお|まずは|引き続き)、|[一-龥]{2}(?:し|始め|見直し|徹底し|重ね|活かし|共感し)、")),
    ("作られた口語", re.compile(r"。でも[、 ]?(?=[ぁ-ゖ一-龥ァ-ヺ])|(?:^|\n)あと[、 ]|。あと[、 ]|んだよね。|じゃん。|のよ。|でしょ。|なんですよね。|ちゃいますね。|(?:^|\n)(?:ところで|そういえば)、")),
    ("AI口ぐせ", re.compile(r"正直、|思わず少し|思わず|気がします。|のかもしれません。|前の版|次の順|次の段|控えの印|画面の頭|検索の欄|領収の束|案内の紙|画面の端に|次のような|しておきましょう|しておきます|作ってくれます|変更していません|変えていません")),
    ("定型の結び", re.compile(r"と言えるでしょう|と言えます|ことでしょう|できるでしょう|極めて重要です|重要ですね|重要です|重要な機会となります|大きなきっかけになります|大切な視点|効果的な方法|生産性を左右します|所存です|誠心誠意|抜本的に|変わらぬご愛顧|完成度の高い一杯|かけがえのないパートナー")),
]

AI_HEADING_RX = re.compile(
    r"の罠|の壁|の指紋|の死守|徹底解剖|逆説\d+[:：]|今日から使える|ビフォー・アフター|書き方の差だけ"
)


def split_sentences_for_sem(text: str) -> list[str]:
    parts = re.split(r"(?<=[。！？!?\n])", text.strip())
    out, buf = [], ""
    for p in parts:
        buf += p
        if len(buf.strip()) >= 8 and re.search(r"[。！？!?\n]$", buf):
            out.append(buf.strip())
            buf = ""
    if len(buf.strip()) >= 8:
        out.append(buf.strip())
    return out


def analyze_headings(tok: Tokenizer, sess: ort.InferenceSession, clean_text: str):
    """Inspect Markdown headings (# ..) for AI catchphrase clichés and section-opening scores."""
    reports = []
    for m in re.finditer(r"(?m)^(#{1,3})\s+(.+)$", clean_text):
        raw_h = m.group(0).strip()
        title = m.group(2).strip()
        flags = []
        hit = AI_HEADING_RX.findall(title)
        if hit:
            flags.append(f"AI見出し語({','.join(dict.fromkeys(hit))})")
        if len(title) >= 28:
            flags.append(f"長すぎ({len(title)}字)")
        seg = clean_text[m.start() : m.start() + 650]
        if len(seg) >= MIN_LEN:
            pt, ml, _, _, _ = score_text(tok, sess, seg)
        else:
            pt, ml = None, None
        reports.append({"heading": raw_h, "section_score": pt, "section_logit": ml, "flags": flags})
    return reports


def strip_cited_markdown(md: str) -> str:
    """Mask YAML frontmatter, fenced code/Mermaid blocks, Markdown tables, images, blockquotes, horizontal rules, and inline `...` citations."""
    s = re.sub(r"\A---\r?\n.*?\r?\n---\s*(?:\r?\n)?", "", md, flags=re.S)
    s = re.sub(r"```.*?```", "", s, flags=re.S)
    lines = []
    for line in s.splitlines():
        ls = line.strip()
        if ls.startswith("|") or ls.startswith(">") or ls.startswith("---") or ls.startswith("!["):
            continue
        lines.append(line)
    s = "\n".join(lines)
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", s)
    s = re.sub(r"`[^`\n]+`", "対象表現", s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return s


def load_artifacts(repo_id: str, model_dir: str | None):
    if model_dir:
        model_path = os.path.join(model_dir, "model.onnx")
        tok_path = os.path.join(model_dir, "tokenizer.json")
    else:
        model_path = hf_hub_download(repo_id, "model.onnx")
        hf_hub_download(repo_id, "model.onnx.data")
        tok_path = hf_hub_download(repo_id, "tokenizer.json")
    tok = Tokenizer.from_file(tok_path)
    so = ort.SessionOptions()
    so.intra_op_num_threads = min(4, os.cpu_count() or 1)
    sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
    return tok, sess


def score_text(tok: Tokenizer, sess: ort.InferenceSession, text: str):
    edge = tok.encode("", add_special_tokens=True).ids
    pre = edge[:1] if len(edge) >= 2 else []
    post = edge[1:2] if len(edge) >= 2 else []
    body = tok.encode(text, add_special_tokens=False).ids
    step = MAX_CHUNK - len(pre) - len(post)
    chunks = [body[i : i + step] for i in range(0, max(len(body), 1), step)]

    logits_all = []
    sems = []
    diags = []
    weights = []
    chunk_reports = []
    for idx, ch in enumerate(chunks):
        inp = np.array([pre + ch + post], dtype=np.int64)
        outs = sess.run(None, {"input_ids": inp})
        lo = outs[0][0]
        s_idx = len(pre)
        e_idx = len(lo) - len(post) if post else len(lo)
        z = lo[s_idx:e_idx]
        logits_all.append(z)
        c_mean = float(z.mean()) if len(z) else 0.0
        c_pt = round(100.0 / (1.0 + math.exp(-c_mean)), 1)

        top_tokens = []
        if len(outs) >= 2 and len(ch) > 0:
            gr = outs[1][0][s_idx:e_idx]
            top_i = np.argsort(gr)[-5:][::-1]
            for ti in top_i:
                if float(gr[ti]) > 0.15:
                    piece = tok.decode([ch[int(ti)]]).replace("\n", "↵").strip()
                    if piece:
                        top_tokens.append(f"{piece}({float(gr[ti]):+.2f})")

        preview = tok.decode(ch[:20]).replace("\n", " ").strip()[:36]
        chunk_reports.append(
            {
                "index": idx,
                "score": c_pt,
                "logit": round(c_mean, 2),
                "preview": preview,
                "top_ai_tokens": top_tokens,
            }
        )

        w_ch = max(len(ch), 1)
        weights.append(w_ch)
        if len(outs) >= 3:
            sems.append(outs[2][0].astype(np.float64))
        if len(outs) >= 4 and outs[3].shape[-1] >= 12:
            diags.append(outs[3][0].astype(np.float64))

    z_concat = np.concatenate(logits_all) if logits_all else np.zeros(1, dtype=np.float32)
    mean_logit = float(z_concat.mean())
    pt = 100.0 / (1.0 + math.exp(-mean_logit))
    sem = None
    if sems:
        v = np.average(sems, axis=0, weights=weights[: len(sems)])
        norm = float(np.linalg.norm(v))
        if norm > 0:
            sem = v / norm
    diag_vec = None
    if diags:
        diag_vec = np.average(diags, axis=0, weights=weights[: len(diags)])
    raw_info = {"body_ids": body, "z_tokens": z_concat, "diag_vec": diag_vec}
    return round(pt, 1), round(mean_logit, 2), sem, chunk_reports, raw_info


def compute_sem_step_cv(tok: Tokenizer, sess: ort.InferenceSession, text: str) -> float | None:
    sents = split_sentences_for_sem(text)
    if len(sents) < 4 or len(sents) > 16:
        return None
    edge = tok.encode("", add_special_tokens=True).ids
    pre = edge[:1] if len(edge) >= 2 else []
    post = edge[1:2] if len(edge) >= 2 else []
    vecs = []
    for s in sents:
        b = tok.encode(s, add_special_tokens=False).ids[:180]
        if len(b) < 3:
            continue
        outs = sess.run(None, {"input_ids": np.array([pre + b + post], dtype=np.int64)})
        if len(outs) >= 3:
            vecs.append(outs[2][0].astype(np.float64))
    if len(vecs) < 4:
        return None
    E = np.stack(vecs, axis=0)
    steps = np.linalg.norm(E[1:] - E[:-1], axis=1)
    m = float(np.mean(steps))
    if m < 1e-6:
        return None
    return round(float(np.std(steps) / m), 3)


def build_neural_diagnosis(
    tok: Tokenizer,
    sess: ort.InferenceSession,
    text: str,
    pt: float,
    mean_logit: float,
    style: dict,
    raw_info: dict,
) -> dict | None:
    diag = raw_info.get("diag_vec")
    z = raw_info.get("z_tokens")
    body_ids = raw_info.get("body_ids") or []
    if diag is None or z is None or len(z) < 6:
        return None

    l00, slid_dla, glob_dla, mlp_dla, base_lg, slot_delta, open_lg, mid_lg, close_lg, ord_p, cord_p, master_dla = [
        float(x) for x in diag[:12]
    ]

    z_std = float(np.std(z))
    z_iqr = float(np.percentile(z, 90) - np.percentile(z, 10))
    z_skew = float(np.mean(((z - z.mean()) / (z_std + 1e-6)) ** 3))

    # Sentence-level token logit averages (single-pass approximation of worst sentence)
    sent_means = []
    cur = []
    for tid, zv in zip(body_ids, z):
        cur.append(float(zv))
        s_piece = tok.decode([int(tid)])
        if re.search(r"[。！？!?\n]", s_piece):
            if len(cur) >= 4:
                sent_means.append(float(np.mean(cur)))
            cur = []
    if len(cur) >= 4:
        sent_means.append(float(np.mean(cur)))
    worst_sent_idx = int(np.argmin(sent_means) + 1) if sent_means else 1
    worst_sent_gap = float(mean_logit - min(sent_means)) if len(sent_means) >= 2 else 0.0

    sem_cv = compute_sem_step_cv(tok, sess, text) if pt < CLEAR_PT else None

    if cord_p < 0.55 or ord_p < 0.18:
        order_state = "broken_flow"
    elif ord_p >= 0.82:
        order_state = "rigid_template"
    else:
        order_state = "natural"

    pos_map = {"opening": open_lg, "middle": mid_lg, "closing": close_lg}
    weakest_pos = min(pos_map, key=pos_map.get)

    # Normalized axis severities (more negative = stronger bottleneck)
    axis_scores = {
        "notation_vocab": l00 - (0.8 if style["kanji_low"] or style["kanji_repeat_low"] else 0.0),
        "local_phrasing": slid_dla * 1.6,
        "global_rhythm": glob_dla * 0.75 - (0.6 if (sem_cv is not None and sem_cv < 0.145) else 0.0),
        "discourse_flow": slot_delta * 1.4 - (0.9 if order_state != "natural" else 0.0),
    }
    primary_bottleneck = min(axis_scores, key=axis_scores.get)

    is_clear = pt >= CLEAR_PT and not (style["chars"] >= 115 and style["commas"] == 0)
    if is_clear:
        failure_mode = "clear"
    elif order_state == "broken_flow":
        failure_mode = "chopped_flow"
    elif len(sent_means) >= 3 and worst_sent_gap >= 1.55 and np.median(sent_means) > -0.8:
        failure_mode = "pinpoint_landmine"
    elif z_skew >= 0.38 and z_iqr >= 3.2:
        failure_mode = "colloquial_camouflage"
    else:
        failure_mode = "global_skeleton"

    # Build targeted prescription grounded in neural evidence
    rx_parts = []
    if is_clear:
        rx_parts.append("全層・談話スロットとも人間圏で安定しています。")
    else:
        if failure_mode == "chopped_flow":
            rx_parts.append("不自然な細切れ改行や文脈切断を順序ヘッドが検知しています。自然な散文段落に戻してください。")
        elif failure_mode == "pinpoint_landmine":
            rx_parts.append(f"全体のトーンは自然ですが、第{worst_sent_idx}文付近（ギャップ -{worst_sent_gap:.1f} logit）だけが強く足を引っ張っています。その文を集中してほぐせばクリア圏に入ります。")
        elif failure_mode == "colloquial_camouflage":
            rx_parts.append("語尾や一部単語だけ口語にしても土台の構文がAIのままです（正の歪度大）。表層の口語足しをやめ、2文の従属結合と骨格変更を行ってください。")

        if style["kanji_low"] or l00 <= -0.9:
            rx_parts.append("表記・語彙層(L00)がAI寄りです。ひらがなに開きすぎた語を通常の漢字に戻し、作られた口語チャンク（.でも／あと／んだよね等）を外してください。")
        if style["kanji_repeat_low"]:
            rx_parts.append(f"漢字熟語の再出現率が {style['kanji_repeat_pct']}% と低く言い換え過多です。中心キーワードは別表現へ変えずにそのまま繰り返してください。")
        if slid_dla <= -0.9 or style["parens"] >= 1:
            rx_parts.append("1文内の言い回し層(Sliding)が減点しています。「〜は、」「〜し、」「〜のは〜です」や丸括弧（〜）を外し、25〜40字の細切れ文を「〜ので」「〜けれど」でつないでください。")
        if glob_dla <= -1.5 or (sem_cv is not None and sem_cv < 0.145):
            rx_parts.append("深層大域層(L12-18)が段落全体の均一テンポを検知しています。見出し直後の案内板を削り、具体的な細部で2文掘り下げてから次へ進む緩急をつけてください。")
        if order_state == "rigid_template" or slot_delta <= -0.8:
            pos_ja = {"opening": "書き出し（第1文）", "middle": "中盤の展開", "closing": "結び（最終文）"}[weakest_pos]
            rx_parts.append(f"文の流れ・構成（特に{pos_ja}、テンプレ度 ord={ord_p:.2f}）が減点要因です。前置き導入や最終文の綺麗なまとめ・感情オチを削り、具体的な事実のまま終えてください。")

    return {
        "failure_mode": failure_mode,
        "primary_bottleneck": primary_bottleneck,
        "axes": {
            "notation_vocab_l00": round(l00, 2),
            "local_phrasing_dla": round(slid_dla, 2),
            "global_rhythm_dla": round(glob_dla, 2),
            "deep_mlp_dla": round(mlp_dla, 2),
            "master_anchor_l18h3": round(master_dla, 2),
            "discourse_slot_delta": round(slot_delta, 2),
        },
        "positions": {
            "opening_logit": round(open_lg, 2),
            "middle_logit": round(mid_lg, 2),
            "closing_logit": round(close_lg, 2),
            "weakest_position": weakest_pos,
        },
        "flow": {
            "order_prob": round(ord_p, 2),
            "char_order_prob": round(cord_p, 2),
            "order_state": order_state,
            "sem_step_cv": sem_cv,
        },
        "distribution": {
            "logit_iqr": round(z_iqr, 2),
            "logit_skew": round(z_skew, 2),
            "worst_sent_index": worst_sent_idx,
            "worst_sent_gap": round(worst_sent_gap, 2),
            "kanji_repeat_pct": style["kanji_repeat_pct"],
        },
        "prescription": " ".join(rx_parts[:3]),
    }


def edit_distance(a: str, b: str) -> int:
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur = dp[j]
            dp[j] = prev if ai == b[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[m]


def short_quote(s: str) -> str:
    s_clean = s.replace("\n", "↵").strip()
    return f"「{s_clean}」" if len(s_clean) <= 12 else f"「{s_clean[:5]}…{s_clean[-5:]}」"


def analyze_style(text: str, pt: float):
    t = text.strip()
    n = len(t)
    ja_len = max(len(re.findall(r"[ぁ-ゖ一-龥ァ-ヺー]", t)), 1)
    kanji_pct = round(len(re.findall(r"[一-龥]", t)) * 100 / ja_len)
    commas = t.count("、")
    ha_comma = len(re.findall(r"は、", t))
    parens = len(re.findall(r"（[^）]{1,60}）|\([^)]{1,60}\)", t))

    # 2〜6字漢字熟語の再出現率（類語言い換え過多の検出）
    compounds = re.findall(r"[一-龥]{2,6}", t)
    comp_counts = collections.Counter(compounds)
    uniq_comp = len(comp_counts)
    rep_comp = sum(1 for c, v in comp_counts.items() if v >= 2)
    kanji_repeat_pct = round(rep_comp * 100.0 / uniq_comp, 1) if uniq_comp >= 1 else 0.0
    kanji_repeat_low = uniq_comp >= 8 and kanji_repeat_pct < 9.5
    kanji_low = n >= 130 and kanji_pct <= 22

    raw_sents = [s.strip() for s in re.split(r"[。！？!?\n]+", t) if len(s.strip()) >= 3]
    sents = [len(s) for s in raw_sents]
    cv = 0.6
    if len(sents) >= 2:
        mean = sum(sents) / len(sents)
        sd = math.sqrt(sum((x - mean) ** 2 for x in sents) / len(sents))
        cv = sd / mean if mean > 0 else 0.0
    max_s = max(sents) if sents else 1
    min_s = min(sents) if sents else 1
    uniform_len = len(sents) >= 3 and cv < 0.22 and (max_s / max(min_s, 1)) < 1.65

    sent_k, stiff_idx = [], 0
    for idx, s in enumerate(raw_sents, 1):
        sja = len(re.findall(r"[ぁ-ゖ一-龥ァ-ヺー]", s))
        if sja >= 15:
            sp = round(len(re.findall(r"[一-龥]", s)) * 100 / sja)
            sent_k.append(sp)
            if not stiff_idx and sja >= 28 and sp >= 38 and len(re.findall(r"[一-龥]{2,}", s)) >= 6:
                stiff_idx = idx
    kanji_spike = stiff_idx > 0 and len(sent_k) >= 2 and (max(sent_k) - min(sent_k)) >= 18
    kanji_high = kanji_pct >= 36 or kanji_spike

    polite, casual = 0, 0
    for s in raw_sents:
        if re.search(r"(?:です|ます|でしょう|ですね|ません|でした|ました|ございます|おります|ください|ましょう)$", s):
            polite += 1
        elif re.search(r"(?:た|だ|ない|かった|てる|でる|ちゃった|うまい|らしい|かな|よう|つもり|のに|困る|重い|気がする|ぶり|好み|いける)$", s):
            casual += 1
    style_mix = polite >= 1 and casual >= 2

    is_clear = pt >= CLEAR_PT
    comma_strip = is_clear and n >= 115 and commas == 0

    issues = []
    if style_mix and not is_clear:
        issues.append("だ調に「です・ます」混在")
    if uniform_len and not is_clear:
        issues.append(f"一文の長さが揃いすぎ（{sents}字）")

    has_topic_lex = False
    for label, rx in AI_BUCKETS:
        hits = []
        for m in rx.finditer(t):
            val = m.group(0).strip()
            if val and val not in hits:
                hits.append(val)
        if hits:
            if label == "主題・枠組み":
                has_topic_lex = True
            q = "".join(short_quote(h) for h in hits[:2]) + (f"他{len(hits) - 2}" if len(hits) > 2 else "")
            issues.append(f"{label} {q}")

    if not has_topic_lex and not is_clear and ha_comma >= 2:
        issues.append(f"「〜は、」の区切り（{ha_comma}回）")
    elif not has_topic_lex and not is_clear and commas >= 6 and (commas * 100 / max(n, 1)) >= 3.2:
        issues.append(f"読点の区切りが多い（{commas}個）")

    if not is_clear and parens >= 1 and (parens >= 2 or n <= 400):
        issues.append(f"丸括弧の補足（{parens}箇所→地の文へ溶かすと改善）")

    bullet_lines = len(re.findall(r"(?m)^\s*(?:[-*+]|\d+\.)\s+", t))
    if not is_clear and bullet_lines >= 3:
        issues.append(f"箇条書き構造（{bullet_lines}行→散文段落へほぐすと改善）")

    heading_hits = []
    for hm in re.finditer(r"(?m)^#{1,3}\s+(.+)$", t):
        ht = hm.group(1).strip()
        if AI_HEADING_RX.search(ht) or len(ht) >= 32:
            heading_hits.append(short_quote(ht))
    if heading_hits:
        q = "".join(heading_hits[:2]) + (f"他{len(heading_hits) - 2}" if len(heading_hits) > 2 else "")
        issues.append(f"見出しのAI調 {q}")

    claude_no = len(re.findall(r"(?<![こそあど])の[一-龥](?=[はがをでにもとへや、。])", t))
    if (t.count("の") * 100 / ja_len) >= 6.8 and claude_no >= 3 and not is_clear:
        issues.append("助詞「の」の連続")
    if kanji_low and not is_clear:
        issues.append(f"ひらがなに開きすぎ（漢字{kanji_pct}%→通常の漢字に戻すと改善）")
    elif kanji_high and not is_clear:
        issues.append(f"{stiff_idx}文目だけ漢語が硬い" if kanji_spike and kanji_pct < 36 else f"漢字が多く硬め（{kanji_pct}%）")
    if kanji_repeat_low and not is_clear:
        issues.append(f"中心語の言い換え過多（漢字熟語の反復率 {kanji_repeat_pct}%→同じ語を繰り返すと改善）")

    # 言語学10レジスター分析に基づく追加診断（明治翻訳語・文頭接続過多・隣接文語彙反復・結び助動詞集中）
    teki_cnt = len(re.findall(r"[一-龥]{2,}的(?:な|に|だ|です|で)", t))
    if not is_clear and teki_cnt >= 3 and (teki_cnt * 1000 / max(n, 1)) >= 4.0:
        issues.append(f"翻訳語「〜的」が多い（{teki_cnt}回→和語や具体描写へ戻すと改善）")

    init_conj = sum(
        1 for s in raw_sents
        if re.match(r"^(?:また、|さらに、|加えて、|しかし、|一方で、|そのため、|したがって、|このように、|つまり、|要するに、|なお、)", s)
    )
    adj_ov_vals = []
    prev_cw = None
    for s in raw_sents:
        cw = set(re.findall(r"[一-龥]{2,}|[ァ-ヶー]{3,}", s))
        if prev_cw and cw:
            adj_ov_vals.append(len(prev_cw & cw) / min(len(prev_cw), len(cw)))
        prev_cw = cw
    adj_lex_overlap_pct = round(sum(adj_ov_vals) * 100.0 / len(adj_ov_vals), 1) if adj_ov_vals else 0.0
    if not is_clear and len(raw_sents) >= 5 and init_conj >= 2 and (init_conj / len(raw_sents)) >= 0.20:
        issues.append(f"文頭接続詞が多い（{init_conj}/{len(raw_sents)}文・隣接語彙反復{adj_lex_overlap_pct}%→接続詞を削り前文の語彙反復で繋ぐと改善）")

    if not is_clear and n >= 250:
        head20 = t[: int(n * 0.2)]
        tail20 = t[int(n * 0.8) :]
        arc_rx = re.compile(r"ましょう|かもしれ(?:ない|ません)|はず(?:だ|です)|だろう|でしょう|てい(?:く|きます)")
        if not arc_rx.search(head20) and len(arc_rx.findall(tail20)) >= 2:
            issues.append("結び20%への助動詞集中（ましょう/かもしれない/だろう等の定型アーク→具体事実で閉じる）")

    # 深層アブレーションに基づく3指標（情報密度UID均一化・言い切り短文欠如・均一段落ブロック）
    info_counts = [len(re.findall(r"[一-龥]{2,}|[ァ-ヶー]{3,}|[0-9０-９]+", s)) for s in raw_sents]
    info_cv = None
    if len(info_counts) >= 5:
        im = sum(info_counts) / len(info_counts)
        if im >= 1.5:
            isd = math.sqrt(sum((x - im) ** 2 for x in info_counts) / len(info_counts))
            info_cv = round(isd / im, 3)
            if not is_clear and info_cv < 0.45:
                issues.append(f"文ごとの情報量が均一（UID化 CV {info_cv:.2f}→重い具体文と短い言い切り文の落差をつけると改善）")

    two_beat_rx = re.compile(r"(?:ので|から|ため|せいで|せいか|ことで|ものの|けれど|けど|だが|ですが|のに)")
    short_cut_cnt = sum(1 for s in raw_sents if len(s) <= 22 and not two_beat_rx.search(s))
    if not is_clear and len(raw_sents) >= 6 and short_cut_cnt == 0:
        issues.append(f"理由なしの言い切り短文が0個（全{len(raw_sents)}文→理由を省いて20字以内で言い切る文を混ぜると改善）")

    paras = [p.strip() for p in re.split(r"\n+", t) if len(p.strip()) >= 8]
    para_cv = None
    if not is_clear and len(paras) >= 3:
        plens = [len(p) for p in paras]
        pm = sum(plens) / len(plens)
        if pm > 0:
            para_cv = round(math.sqrt(sum((x - pm) ** 2 for x in plens) / len(plens)) / pm, 3)
            one_sent_p = sum(1 for p in paras if len([x for x in re.split(r"[。！？!?]", p) if len(x.strip()) >= 4]) <= 1)
            if one_sent_p == 0 and para_cv < 0.25:
                issues.append(f"段落ボリュームが均一（{len(paras)}段落すべて複文・CV {para_cv:.2f}→1文だけの短い段落を混ぜると改善）")

    if comma_strip:
        issues.append("読点が0個（不自然）")

    return {
        "chars": n,
        "sentences": len(sents),
        "sentence_lengths": sents,
        "commas": commas,
        "ha_commas": ha_comma,
        "parens": parens,
        "kanji_pct": kanji_pct,
        "kanji_repeat_pct": kanji_repeat_pct,
        "adj_lex_overlap_pct": adj_lex_overlap_pct,
        "info_density_cv": info_cv,
        "short_cut_sents": short_cut_cnt,
        "para_len_cv": para_cv,
        "kanji_low": kanji_low,
        "kanji_repeat_low": kanji_repeat_low,
        "issues": issues,
        "short_warning": n < MIN_LEN,
    }


def read_input(text_arg: str | None, file_arg: str | None) -> str:
    if text_arg is not None:
        return text_arg.strip()
    if file_arg is not None:
        return open(file_arg, encoding="utf-8").read().strip()
    return sys.stdin.read().strip()


def analyze_sentence_impacts(tok, sess, text: str, base_logit: float, max_sents: int = 20) -> list[dict]:
    """Leave-one-sentence-out で各文がどれだけ AI 判定 (mean_logit) を押し下げているかを診断する。"""
    parts = [s.strip() for s in re.split(r"(?<=[。！？!?])|\n+", text) if s.strip()]
    if len(parts) < 2 or len(parts) > max_sents:
        return []
    impacts = []
    for idx, sent in enumerate(parts):
        if len(sent) < 6:
            continue
        rest = "".join(p for j, p in enumerate(parts) if j != idx)
        if len(rest) < 25:
            continue
        _, lg_wo, _, _, _ = score_text(tok, sess, rest)
        d_lg = round(lg_wo - base_logit, 2)
        impacts.append({
            "index": idx + 1,
            "delta_logit_if_removed": d_lg,
            "text": sent,
        })
    impacts.sort(key=lambda x: x["delta_logit_if_removed"], reverse=True)
    return impacts[:6]


def main():
    ap = argparse.ArgumentParser(description="Setsuna AI赤ペン CLI (v1.5.0)")
    ap.add_argument("--text", help="採点する文章")
    ap.add_argument("--file", help="採点するテキストファイル")
    ap.add_argument("--orig-text", help="比較元の文章（意味一致率・変更率を算出）")
    ap.add_argument("--orig", help="比較元のテキストファイル")
    ap.add_argument("--mask-quotes", action="store_true", help="Markdownのコードブロック・表・引用(> )・インライン(`...`)を除外して地の文のみを採点")
    ap.add_argument("--chunks", action="store_true", help="長文のチャンク別スコアとAI寄与トークンを表示")
    ap.add_argument("--sentences", action="store_true", help="文ごとのAI寄与（削除時のlogit改善量）を診断")
    ap.add_argument("--check-headings", action="store_true", help="各見出しのAI表現と直後段落の立ち上がりスコアを個別に診断")
    ap.add_argument("--repo", default=DEFAULT_REPO, help="Hugging Face モデル ID")
    ap.add_argument("--model-dir", help="ローカルのモデルディレクトリを直接指定")
    ap.add_argument("--json", action="store_true", help="JSON形式で出力")
    args = ap.parse_args()

    raw_text = read_input(args.text, args.file)
    if not raw_text:
        print("エラー: 採点する文章が空です。", file=sys.stderr)
        sys.exit(1)

    eval_target = strip_cited_markdown(raw_text) if args.mask_quotes else raw_text
    if not eval_target:
        print("エラー: マスク後の採点対象本文が空です。", file=sys.stderr)
        sys.exit(1)

    tok, sess = load_artifacts(args.repo, args.model_dir)
    pt, mean_logit, sem, chunk_reports, raw_info = score_text(tok, sess, eval_target)
    style = analyze_style(eval_target, pt)
    smooth_score = round(100.0 / (1.0 + math.exp(-mean_logit / 3.5)), 1)
    diagnosis = build_neural_diagnosis(tok, sess, eval_target, pt, mean_logit, style, raw_info)

    worst_chunk = min(chunk_reports, key=lambda c: c["logit"]) if chunk_reports else None

    public_style = {k: v for k, v in style.items() if k not in ("kanji_low", "kanji_repeat_low")}
    result = {
        "score": pt,
        "smooth_score": smooth_score,
        "mean_logit": mean_logit,
        "cleared": pt >= CLEAR_PT and style["chars"] >= MIN_LEN and not (style["chars"] >= 115 and style["commas"] == 0),
        "masked_quotes": args.mask_quotes,
        **public_style,
    }
    if diagnosis is not None:
        result["diagnosis"] = diagnosis
    if worst_chunk is not None and worst_chunk.get("top_ai_tokens"):
        result["top_ai_tokens"] = worst_chunk["top_ai_tokens"]
    if args.mask_quotes:
        result["raw_chars"] = len(raw_text)
    if len(chunk_reports) > 1 and worst_chunk is not None:
        result["chunk_count"] = len(chunk_reports)
        result["worst_chunk"] = worst_chunk
    if args.chunks:
        result["chunks"] = chunk_reports
    sent_impacts = (
        analyze_sentence_impacts(tok, sess, eval_target, mean_logit)
        if (args.sentences or (pt < CLEAR_PT and len(eval_target) <= 1800))
        else []
    )
    if sent_impacts:
        result["sentence_impacts"] = sent_impacts
    heading_reports = analyze_headings(tok, sess, eval_target) if args.check_headings else []
    if args.check_headings:
        result["headings"] = heading_reports

    if args.orig_text is not None or args.orig is not None:
        orig_raw = read_input(args.orig_text, args.orig)
        orig_eval = strip_cited_markdown(orig_raw) if args.mask_quotes else orig_raw
        orig_pt, orig_logit, orig_sem, _, _ = score_text(tok, sess, orig_eval)
        sim = round(float(np.dot(orig_sem, sem)) * 100) if (orig_sem is not None and sem is not None) else None
        dist = edit_distance(orig_eval, eval_target)
        edit_pct = round(100 * dist / max(len(orig_eval), 1))
        result["orig_score"] = orig_pt
        result["orig_logit"] = orig_logit
        result["delta"] = round(pt - orig_pt, 1)
        result["delta_logit"] = round(mean_logit - orig_logit, 2)
        result["semantic_similarity"] = sim
        result["edit_ratio"] = edit_pct
        if sim is not None and sim < 50:
            result["cleared"] = False

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        status = "クリア（人間寄り）" if result["cleared"] else ("人間寄り" if pt >= CLEAR_PT else "AI寄り")
        mask_note = f"・マスク前{len(raw_text)}字" if args.mask_quotes else ""
        print(f"スコア: {pt}点 [{status}] (smooth={smooth_score}, logit={mean_logit:+.2f})（{style['chars']}字{mask_note}・{style['sentences']}文・読点{style['commas']}個・漢字{style['kanji_pct']}%・熟語反復{style['kanji_repeat_pct']}%）")
        if "orig_score" in result:
            print(f"比較: {result['orig_score']}点 → {pt}点（{result['delta']:+.1f}点, logit {result['delta_logit']:+.2f}） / 意味の一致: {result['semantic_similarity']}% / 変更率: {result['edit_ratio']}%")
        if style["short_warning"]:
            print("注意: 110字未満のため点数が安定しないことがあります。")
        if diagnosis is not None:
            ax = diagnosis["axes"]
            ps = diagnosis["positions"]
            fl = diagnosis["flow"]
            cv_note = f" / 意味歩幅CV={fl['sem_step_cv']}" if fl["sem_step_cv"] is not None else ""
            print(
                f"内部回路診断 [{diagnosis['failure_mode']} / 最弱軸={diagnosis['primary_bottleneck']}]: "
                f"表記L00={ax['notation_vocab_l00']:+.2f}, 言い回し={ax['local_phrasing_dla']:+.2f}, "
                f"段落大域={ax['global_rhythm_dla']:+.2f}, 談話SLOT={ax['discourse_slot_delta']:+.2f}"
            )
            print(
                f"位置・流れ: 冒頭={ps['opening_logit']:+.2f} / 中盤={ps['middle_logit']:+.2f} / 結び={ps['closing_logit']:+.2f} "
                f"| 文順ord={fl['order_prob']:.2f}({fl['order_state']}){cv_note}"
            )
            print(f"処方箋: {diagnosis['prescription']}")
        if result.get("top_ai_tokens"):
            print(f"AI寄与上位トークン: {' / '.join(result['top_ai_tokens'][:6])}")
        if sent_impacts:
            print("文別AI寄与（正の値が大きい文ほどAI判定を強めている）:")
            for si in sent_impacts[:4]:
                print(f"  文#{si['index']:02d} ({si['delta_logit_if_removed']:+5.2f} logit): {si['text'][:60]}")
        if len(chunk_reports) > 1 and worst_chunk is not None and (not result["cleared"] or args.chunks):
            tops = " / ".join(worst_chunk["top_ai_tokens"][:4]) or "なし"
            print(f"最弱チャンク: #{worst_chunk['index']} ({worst_chunk['score']}点, logit {worst_chunk['logit']:+.2f}) 「{worst_chunk['preview']}…」 [急所: {tops}]")
        if args.chunks and len(chunk_reports) > 1:
            print("チャンク別内訳:")
            for c in chunk_reports:
                tops = ", ".join(c["top_ai_tokens"][:3])
                extra = f" | 急所: {tops}" if tops else ""
                print(f"  #{c['index']:02d}: {c['score']:5.1f}点 ({c['logit']:+6.2f}) | {c['preview']}{extra}")
        if args.check_headings and heading_reports:
            print(f"見出し別診断（全{len(heading_reports)}件）:")
            for h in heading_reports:
                sc_s = f"{h['section_score']:5.1f}点" if h["section_score"] is not None else "  ---"
                fl_s = f" [{', '.join(h['flags'])}]" if h["flags"] else ""
                print(f"  {sc_s} | {h['heading']}{fl_s}")
        if style["issues"]:
            print("検出されたAIのくせ:")
            for it in style["issues"]:
                print(f"  - {it}")
        else:
            print("検出されたAIのくせ: なし")


if __name__ == "__main__":
    main()
