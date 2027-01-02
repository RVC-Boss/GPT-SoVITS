# -*- coding: utf-8 -*-
"""生成常用多音字候选读音表 GPT_SoVITS/text/char_readings.json。

思路：单靠 pypinyin 的 heteronym 会带出大量生僻/古音/地名读音（如 六→lu4、年→ning4），
不适合作为「多音字候选」展示。这里用 jieba 词典里每个词的词频 × pypinyin 的实际词内读音
统计每个汉字各读音的使用权重，只保留常用读音：

    - 主读音（单字默认读音）始终保留；
    - 其余读音需满足：占比 >= 0.5% 或 词频权重 >= 160；
    - 补充：在 jieba 词频中未出现（权重为 0）、但在 pypinyin 短语词典中出现于 >=2 个词条的
      读音也保留（如 地→de5）。

运行环境：带 pypinyin 与 jieba_fast 的 GPT-SoVITS runtime。
    runtime/python.exe tools/build_char_readings.py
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
