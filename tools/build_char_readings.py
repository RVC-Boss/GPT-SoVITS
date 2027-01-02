# -*- coding: utf-8 -*-
"""生成常用多音字候选表 GPT_SoVITS/text/char_readings.json。

用法：runtime/python.exe tools/build_char_readings.py
"""

import json
import os
from collections import defaultdict

import jieba_fast
from pypinyin import Style, pinyin
from pypinyin.contrib.tone_convert import to_tone3
from pypinyin.phrases_dict import phrases_dict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "GPT_SoVITS", "text", "char_readings.json")

MIN_SHARE = 0.005
MIN_WEIGHT = 160.0
MIN_PHRASE_SUPPORT = 2


def main():
    dict_path = os.path.join(os.path.dirname(jieba_fast.__file__), "dict.txt")
    weighted = defaultdict(lambda: defaultdict(float))
    with open(dict_path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue
            word, freq = parts[0], float(parts[1])
            if not word or any(not ("\u4e00" <= ch <= "\u9fff") for ch in word):
                continue
            try:
                pys = pinyin(word, style=Style.TONE3, neutral_tone_with_five=True, heteronym=False)
            except Exception:
                continue
            if len(pys) != len(word):
                continue
            for ch, py in zip(word, pys):
                if py and py[0]:
                    weighted[ch][py[0]] += freq

    phrase_support = defaultdict(lambda: defaultdict(int))
    for _phrase, readings in phrases_dict.items():
        for ch, pys in zip(_phrase, readings):
            for py in pys:
                t = to_tone3(py)
                if t and not t[-1].isdigit():
                    t += "5"
                phrase_support[ch][t] += 1

    out = {}
    for ch, counts in weighted.items():
        total = sum(counts.values()) or 1.0
        primary = max(counts.items(), key=lambda kv: kv[1])[0]
        kept = []
        for r, w in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            if r == primary or (w / total) >= MIN_SHARE or w >= MIN_WEIGHT:
                kept.append(r)
        for r, c in phrase_support.get(ch, {}).items():
            if r not in kept and r not in counts and c >= MIN_PHRASE_SUPPORT:
                kept.append(r)
        if len(kept) >= 2:
            out[ch] = kept

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
    print("wrote", OUT, "chars", len(out))
    for ch in "六十年行长的了地说和乐":
        print(ch, out.get(ch))


if __name__ == "__main__":
    main()
