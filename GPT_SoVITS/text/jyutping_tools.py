# -*- coding: utf-8 -*-
"""粤拼解析与多音字候选（供粤语 G2P 预览与改音使用）。"""

import difflib
import json
import os
import re
from functools import lru_cache

_HERE = os.path.dirname(os.path.abspath(__file__))
_READINGS_PATH = os.path.join(_HERE, "cantonese_readings.json")
try:
    with open(_READINGS_PATH, encoding="utf-8") as _rf:
        _YUE_READINGS = json.load(_rf)
except Exception:
    _YUE_READINGS = {}

_ONSETS = ["", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "ng", "gw", "kw", "w", "h", "z", "c", "s", "j"]
_NUCLEUS = ["aa", "a", "e", "i", "o", "u"]
_RHYME_EXTRA = ["oe", "oen", "oeng", "oet", "oek", "eoi", "eon", "eot", "yu", "yun", "yut", "m", "ng"]
_CODA = ["", "i", "u", "m", "n", "ng", "p", "t", "k"]
_JYUTPING_RE = re.compile(r"^([gk]w?|ng|[bpmfdtnlhwzcsj]?)(?![1-6]?$)((aa?|oe?|eo?|y?u|i?)(ng|[iumnptk]?))([1-6]?)$")


def _build_valid_bases():
    bases = set()
    for o in _ONSETS:
        for r in [n + c for n in _NUCLEUS for c in _CODA] + _RHYME_EXTRA:
            if _JYUTPING_RE.fullmatch(o + r + "1"):
                bases.add(o + r)
    # 成音节鼻音 m / ng
    bases.update({"m", "ng"})
    return bases


_VALID_BASES = _build_valid_bases()
_VALID_BASES_SORTED = sorted(_VALID_BASES)


def parse_jyutping_token(token):
    """返回 ok, phones, token, note, standard, fuzzy, error。"""
    res = {
        "ok": False,
        "phones": [],
        "token": "",
        "note": "",
        "standard": False,
        "fuzzy": False,
        "error": "",
    }
    raw = token.strip().lower() if isinstance(token, str) else ""
    if not raw:
        res["error"] = "空音节"
        return res

    m = re.fullmatch(r"([a-z]+)([1-6])?", raw)
    if not m:
        res["error"] = "包含无法识别的字符（仅支持拉丁字母和 1-6 声调数字）"
        return res
    base, tone = m.group(1), m.group(2)
    notes = []
    if tone is None:
        tone = "1"
        notes.append("未标声调，按1声处理")

    if base in _VALID_BASES:
        canon_base = base
        standard = not notes
        fuzzy = False
    else:
        res["error"] = f'无法识别的粤拼"{base}"（不做近似）'
        return res

    canonical = canon_base + tone
    from text import cantonese

    phones, _w2p = cantonese.jyuping_to_initials_finals_tones([canonical])
    if len(phones) != 2:
        res["error"] = "无法解析为声母+韵母"
        return res

    res.update(
        ok=True,
        phones=list(phones),
        token=canonical,
        note="；".join(notes),
        standard=standard,
        fuzzy=fuzzy,
    )
    return res


@lru_cache(maxsize=4096)
def get_char_readings_yue(char):
    """单字常用粤拼；未收录时取 ToJyutping 默认读音。"""
    readings = _YUE_READINGS.get(char)
    if readings:
        out = [r for r in readings if re.fullmatch(r"[a-z]+[1-6]", r or "")]
        if out:
            return tuple(out)
    try:
        import ToJyutping

        lst = ToJyutping.get_jyutping_list(char)
        if lst and lst[0][1]:
            return (lst[0][1],)
    except Exception:
        pass
    return ()
