# -*- coding: utf-8 -*-
"""生成常用粤语多音字候选表 GPT_SoVITS/text/cantonese_readings.json。

数据来源：rime-cantonese 的 jyut6ping3.words.dict.yaml（词条 + 粤拼，约 22 万词）。
统计每个字在各个粤拼读音下出现的词条数，只保留词条数 >= MIN_SUPPORT 的常用读音，
过滤掉 ToJyutping 候选里大量生僻异读（如 六→liu1、年→lin2、十→sap1）。
繁体字直接统计；简体字通过 OpenCC(t2s) 聚合对应繁体字的读音计数。

    runtime/python.exe tools/build_cantonese_readings.py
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

    # 合并：繁体字用自己的计数，简体字用聚合计数
    merged = {}
    for ch, readings in cnt.items():
        merged[ch] = dict(readings)
    for ch, readings in simp_agg.items():
        # 简化字本身也在词表里（如 唔/嘅）时取并集，通常两者都是同一批口语字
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
