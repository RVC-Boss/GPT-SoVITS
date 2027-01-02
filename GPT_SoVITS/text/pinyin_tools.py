# -*- coding: utf-8 -*-
"""拼音解析与多音字候选（只用 opencpop-strict 的原版声韵母表）。"""

import json
import os
import re
from functools import lru_cache

_HERE = os.path.dirname(os.path.abspath(__file__))
_MAP_PATH = os.path.join(_HERE, "opencpop-strict.txt")

# 无声调拼音 -> (声母符号, 韵母符号)
PINYIN_TO_SYMBOL = {}
with open(_MAP_PATH, encoding="utf-8") as _f:
    for _line in _f:
        _line = _line.strip()
        if not _line:
            continue
        _k, _v = _line.split("\t")
        _c, _fin = _v.split(" ")
        PINYIN_TO_SYMBOL[_k] = (_c, _fin)

_INITIALS = [
    "zh", "ch", "sh",
    "b", "p", "m", "f", "d", "t", "n", "l",
    "g", "k", "h", "j", "q", "x",
    "r", "z", "c", "s", "y", "w",
]
_ZERO_SYMBOLS = ("AA", "EE", "OO")

# 零声母音节 -> (零声母符号, 韵母符号)
_ZERO_FINALS = {}
# 拼写韵母 -> {符号韵母: 声母集合}
_ORTH_FINAL_SYMBOLS = {}
for _k, (_cs, _vs) in PINYIN_TO_SYMBOL.items():
    if _cs in _ZERO_SYMBOLS:
        _ZERO_FINALS[_k] = (_cs, _vs)
        continue
    _ini = ""
    for _x in _INITIALS:
        if _k.startswith(_x) and len(_k) > len(_x):
            _ini = _x
            break
    if not _ini:
        continue
    _orth = _k[len(_ini):]
    _ORTH_FINAL_SYMBOLS.setdefault(_orth, {}).setdefault(_vs, set()).add(_ini)

# 默认符号；冲突项由 _final_symbol 特判
_DEFAULT_FINAL_SYMBOL = {
    orth: next(iter(syms)) for orth, syms in _ORTH_FINAL_SYMBOLS.items()
}
_VALID_FINALS = set(_ORTH_FINAL_SYMBOLS.keys())

_TONED_VOWELS = {
    "ā": ("a", 1), "á": ("a", 2), "ǎ": ("a", 3), "à": ("a", 4),
    "ē": ("e", 1), "é": ("e", 2), "ě": ("e", 3), "è": ("e", 4),
    "ī": ("i", 1), "í": ("i", 2), "ǐ": ("i", 3), "ì": ("i", 4),
    "ō": ("o", 1), "ó": ("o", 2), "ǒ": ("o", 3), "ò": ("o", 4),
    "ū": ("u", 1), "ú": ("u", 2), "ǔ": ("u", 3), "ù": ("u", 4),
    "ǖ": ("v", 1), "ǘ": ("v", 2), "ǚ": ("v", 3), "ǜ": ("v", 4),
    "ü": ("v", 0),
}

_FULLWIDTH_DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")


def _final_symbol(initial, orth):
    """声母 + 拼写韵母 -> 韵母符号。"""
    if orth == "i":
        if initial in ("z", "c", "s"):
            return "i0"
        if initial in ("zh", "ch", "sh", "r"):
            return "ir"
        return "i"
    if initial in ("j", "q", "x", "y"):
        if orth == "u":
            return "v"
        if orth == "ue":
            return "ve"
        if orth == "uan":
            return "van"
        if orth == "un":
            return "vn"
    if initial == "y":
        if orth == "an":
            return "En"
        if orth == "e":
            return "E"
    return _DEFAULT_FINAL_SYMBOL.get(orth)


def _zero_initial_symbol(orth):
    """零声母音节的声母符号。"""
    if not orth:
        return None
    return {"a": "AA", "e": "EE", "o": "OO", "i": "y", "u": "w", "v": "y"}.get(orth[0])


def parse_pinyin(token):
    """解析单个拼音音节，返回 {ok, phones, token, note, standard, fuzzy, error}。"""
    res = {
        "ok": False,
        "phones": [],
        "token": "",
        "note": "",
        "standard": False,
        "fuzzy": False,
        "error": "",
    }
    raw = token.strip() if isinstance(token, str) else ""
    if not raw:
        res["error"] = "空音节"
        return res

    s = raw.lower().translate(_FULLWIDTH_DIGITS)
    notes = []

    # 声调符号 -> 字母 + 声调
    tone = 0
    buf = []
    for ch in s:
        if ch in _TONED_VOWELS:
            base, t = _TONED_VOWELS[ch]
            buf.append(base)
            if t:
                tone = t
        else:
            buf.append(ch)
    s = "".join(buf)

    # 末尾数字声调
    m = re.search(r"([0-5])\s*$", s)
    if m:
        d = int(m.group(1))
        tone = 5 if d == 0 else d
        s = s[: m.start()]

    # ü -> v
    s = s.replace("u:", "v")

    if not s or not re.fullmatch(r"[a-z]+", s):
        res["error"] = "包含无法识别的字符（仅支持拼音字母、声调符号和 0-5 声调数字）"
        return res

    if tone == 0:
        tone = 1
        notes.append("未标声调，按1声")

    # 标准音节查表
    entry = PINYIN_TO_SYMBOL.get(s)
    if entry is not None:
        c_sym, v_sym = entry
        res.update(
            ok=True,
            phones=[c_sym, f"{v_sym}{tone}"],
            token=f"{s}{tone}",
            note="；".join(notes),
            standard=True,
        )
        return res

    # 非标准拼写：原版声母 + 原版韵母
    initial = ""
    orth = s
    for ini in sorted(_INITIALS, key=len, reverse=True):
        if s.startswith(ini) and len(s) > len(ini):
            initial, orth = ini, s[len(ini):]
            break

    if orth not in _VALID_FINALS:
        res["error"] = f'无法识别的拼写：韵母"{orth}"不在原版声韵母表'
        return res

    if initial:
        v_sym = _final_symbol(initial, orth)
        if v_sym is None:
            res["error"] = f'无法识别的拼写：声母"{initial}"+韵母"{orth}"无法映射到原版音素'
            return res
        res.update(
            ok=True,
            phones=[initial, f"{v_sym}{tone}"],
            token=f"{initial}{orth}{tone}",
            note="；".join(notes + ["非标准拼写（合法声母+韵母组合）"]),
            standard=False,
        )
        return res

    zs = _zero_initial_symbol(orth)
    v_sym = _final_symbol("", orth)
    if zs is None or v_sym is None:
        res["error"] = f'无法识别的拼写：韵母"{orth}"无法映射到原版音素'
        return res
    res.update(
        ok=True,
        phones=[zs, f"{v_sym}{tone}"],
        token=f"{orth}{tone}",
        note="；".join(notes + ["非标准拼写（零声母+韵母组合）"]),
        standard=False,
    )
    return res


def split_edit_tokens(text):
    if not text:
        return []
    text = str(text).strip()
    if not text:
        return []
    return [t for t in re.split(r"[\s,，;；]+", text) if t]


_READINGS_PATH = os.path.join(_HERE, "char_readings.json")
try:
    with open(_READINGS_PATH, encoding="utf-8") as _rf:
        _COMMON_READINGS = json.load(_rf)
except Exception:
    _COMMON_READINGS = {}


@lru_cache(maxsize=4096)
def get_char_readings(char):
    """单字常用读音（tone3）；未收录时取 pypinyin 主读音。"""
    readings = _COMMON_READINGS.get(char)
    if readings:
        return tuple(r for r in readings if parse_pinyin(r)["ok"])
    try:
        from pypinyin import Style, pinyin

        res = pinyin(char, style=Style.TONE3, neutral_tone_with_five=True)
    except Exception:
        return ()
    if res and res[0] and res[0][0] and parse_pinyin(res[0][0])["ok"]:
        return (res[0][0],)
    return ()
