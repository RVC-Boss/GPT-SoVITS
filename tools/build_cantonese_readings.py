# -*- coding: utf-8 -*-
"""生成常用粤语多音字候选表 GPT_SoVITS/text/cantonese_readings.json（数据来自 rime-cantonese 词表）。

用法：runtime/python.exe tools/build_cantonese_readings.py
"""

import json
import os
import re
import sys
import urllib.request
from collections import defaultdict

from opencc import OpenCC
import ToJyutping

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "GPT_SoVITS", "text", "cantonese_readings.json")
WORDS_URL = "https://cdn.jsdelivr.net/gh/rime/rime-cantonese@main/jyut6ping3.words.dict.yaml"
LOCAL_WORDS = os.path.join(ROOT, "TEMP", "jyut6ping3.words.dict.yaml")
MIN_SUPPORT = 25


def load_counts():
    path = LOCAL_WORDS
    if not os.path.exists(path):
        path = os.path.join(ROOT, "TEMP", "_jyut6ping3.words.dict.yaml")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(WORDS_URL, path)
    cnt = defaultdict(lambda: defaultdict(int))
    started = False
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not started:
                if line.strip() == "...":
                    started = True
                continue
            if not line.strip() or line.startswith("#"):
                continue
            parts = re.split(r"\t| {2,}", line.strip())
            if len(parts) < 2:
                parts = line.split()
            if len(parts) < 2:
                continue
            word = parts[0]
            syls = parts[1].split()
            if len(word) != len(syls):
                continue
            seen = set()
            for ch, syl in zip(word, syls):
                if not ("\u4e00" <= ch <= "\u9fff"):
                    continue
                if (ch, syl) in seen:
                    continue
                seen.add((ch, syl))
                cnt[ch][syl] += 1
    return cnt


def main():
    cnt = load_counts()
    t2s = OpenCC("t2s")
    simp_agg = defaultdict(lambda: defaultdict(int))
    for ch, readings in cnt.items():
        s = t2s.convert(ch)
        if len(s) != 1 or not ("\u4e00" <= s <= "\u9fff"):
            continue
        if s == ch:
            continue
        for r, c in readings.items():
            simp_agg[s][r] += c

    # 繁体用原计数，简体用聚合计数
    merged = {}
    for ch, readings in cnt.items():
        merged[ch] = dict(readings)
    for ch, readings in simp_agg.items():
        base = merged.setdefault(ch, {})
        for r, c in readings.items():
            if c > base.get(r, 0):
                base[r] = c

    out = {}
    for ch, readings in merged.items():
        kept = [(r, c) for r, c in readings.items() if c >= MIN_SUPPORT]
        if len(kept) < 2:
            continue
        # 首选读音（ToJyutping 默认）排在最前
        default_reading = None
        try:
            lst = ToJyutping.get_jyutping_list(ch)
            if lst and lst[0][1]:
                default_reading = lst[0][1]
        except Exception:
            pass
        kept.sort(key=lambda kv: (-kv[1], kv[0]))
        rlist = [r for r, _ in kept]
        if default_reading in rlist:
            rlist.remove(default_reading)
            rlist.insert(0, default_reading)
        out[ch] = rlist

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
    print("wrote", OUT, "chars", len(out))
    for ch in "行長长好重乐樂六十年十的咗啲咁唔嘅係喺佢嘢冇哋嚟地得着和話话銀银":
        print(ch, out.get(ch))


if __name__ == "__main__":
    sys.exit(main())
