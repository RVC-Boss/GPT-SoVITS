# -*- coding: utf-8 -*-
"""拼音解析 / 多音字候选工具（供 G2P 实时预览与手工改音使用）。

- ``parse_pinyin(token)``：解析单个拼音音节（只用原版普通话声韵母表）。
  1) 标准音节直接查 opencpop-strict.txt；
  2) 非标准拼写只放宽到「原版合法声母 + 原版合法韵母」的组合（如 duang1=d+uang、biu4=b+iu、
     fiao2=f+iao），音素仍按原版声母/韵母符号映射；
  3) 声母或韵母不在原版表里的拼写（如 iai、ng、-h/-q 韵尾等）一律拒绝。
  声调支持：末尾数字 0-5（0 视作轻声 5）、声调符号（ā á ǎ à 等）；
  未标声调时默认按 1 声处理，并在 note 中说明。
- ``split_edit_tokens(text)``：把编辑框文本拆成音节列表。
- ``get_char_readings(char)``：返回单字的常用多音字候选读音（tone3，带数字调）。
"""

import json
import os
import re
from functools import lru_cache

_HERE = os.path.dirname(os.path.abspath(__file__))
_MAP_PATH = os.path.join(_HERE, "opencpop-strict.txt")

# pinyin(无声调，含 v 写法) -> (声母符号, 韵母符号)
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

# 零声母音节：a/ai/an/... -> (零声母占位符号, 韵母符号)
_ZERO_FINALS = {}
# 普通声母 + 韵母：orth_final -> {final_symbol: set(initials)}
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

# 取每个拼写韵母的默认符号（冲突项在 _final_symbol 里按声母特判）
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
    """给定声母字符串和拼写韵母，返回原版 symbols2 里的韵母符号；无法识别返回 None。"""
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
    """零声母音节的声母占位符号（与原版表一致：a→AA/e→EE/o→OO/i→y/u→w/ü→y）。"""
    if not orth:
        return None
    return {"a": "AA", "e": "EE", "o": "OO", "i": "y", "u": "w", "v": "y"}.get(orth[0])


def parse_pinyin(token):
    """解析单个拼音音节（原版声韵母表；非标准拼写仅允许合法声母+韵母组合）。

    返回 dict:
        ok(bool)      是否解析成功
        phones(list)  音素列表 [声母符号, 带调韵母符号]（与模型原版音素一致）
        token(str)    规范化后的音节写法（带数字调，如 ``ni3`` / ``duang1``）
        note(str)     处理说明（未标调、非标准组合等）
        standard(bool) 是否标准普通话音节（在 opencpop-strict 表中）
        fuzzy(bool)   恒为 False（保留字段兼容旧调用）
        error(str)    失败原因（ok=False 时）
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
    raw = token.strip() if isinstance(token, str) else ""
    if not raw:
        res["error"] = "空音节"
        return res

    s = raw.lower().translate(_FULLWIDTH_DIGITS)
    notes = []

    # 1) 声调符号 -> 字母 + 声调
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

    # 2) 末尾数字声调
    m = re.search(r"([0-5])\s*$", s)
    if m:
        d = int(m.group(1))
        tone = 5 if d == 0 else d
        s = s[: m.start()]

    # 3) 统一 ü -> v
    s = s.replace("u:", "v")

    if not s or not re.fullmatch(r"[a-z]+", s):
        res["error"] = "包含无法识别的字符（仅支持拼音字母、声调符号和 0-5 声调数字）"
        return res

    if tone == 0:
        tone = 1
        notes.append("未标声调，按1声")

    # 4) 标准音节直接查原版表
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

    # 5) 非标准拼写：只放宽到「原版合法声母 + 原版合法韵母」组合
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
    """把编辑框里的拼音文本拆成音节列表（空白/逗号/分号分隔）。"""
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
    """返回单字的常用读音列表（tone3 带数字调）。

    数据来自 char_readings.json（按词频从 pypinyin 读音中筛出的常用多音字读音），
    不再使用 pypinyin heteronym 的全量生僻读音（例如 六→lu4、年→ning4 这类不会出现）。
    未收录的字返回其单字主读音（仅 1 个，不标记为多音字）。
    """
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
