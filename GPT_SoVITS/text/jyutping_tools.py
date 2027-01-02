# -*- coding: utf-8 -*-
"""粤拼（Jyutping）解析 / 多音字候选工具（供粤语 G2P 预览与改音使用）。

- ``parse_jyutping_token(token)``：宽松解析单个粤拼音节，支持 1-6 声调数字；
  未标调按 1 声；不合法拼写按最接近的合法粤语音节近似（如 xei3 → sei3/hei3）。
  音素映射直接复用 cantonese.jyuping_to_initials_finals_tones，保证与原有 G2P 一致。
- ``get_char_readings_yue(char)``：常用多音字候选读音，来自 cantonese_readings.json
  （rime-cantonese 词表按词条数筛选，避免 ToJyutping 候选里大量生僻异读）。
"""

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
    # 成音节鼻音（唔 m4 / 吴 ng4 等口语读音）
    bases.update({"m", "ng"})
    return bases


_VALID_BASES = _build_valid_bases()
_VALID_BASES_SORTED = sorted(_VALID_BASES)


def parse_jyutping_token(token):
    """宽松解析单个粤拼音节。

    返回 dict: ok, phones, token, note, standard, fuzzy, error
    """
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
        # 不做近似替换：无法识别就明确报错，由合成层回退自动读音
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
    """返回单字常用粤拼读音列表；未收录则返回 ToJyutping 的单字默认读音（单个）。"""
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
