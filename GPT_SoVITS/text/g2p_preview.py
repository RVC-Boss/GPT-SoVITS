# -*- coding: utf-8 -*-
"""G2P 实时预览：文本 -> 逐字拼音/音素列表、多音字候选、手工改音应用。

预览与合成共用 ``g2p_segment``，保证"看到的"和"合成用的"一致。
"""

import html
import re

from text import cantonese, chinese2, symbols2
from text.cleaner import clean_text
from text.LangSegmenter import LangSegmenter

_SYMBOLS_V2 = set(symbols2.symbols)
_ZH_SPECIAL = ("￥", "^")

_LANG_LABEL = {
    "zh": "中文",
    "yue": "粤语",
    "en": "英文",
    "ja": "日文",
    "ko": "韩文",
}


def split_lang_segments(text, language):
    """按 languages 模式切分文本为 [(lang, text), ...]（与合成时的切分逻辑一致）。"""
    textlist = []
    langlist = []
    if language == "all_zh":
        for tmp in LangSegmenter.getTexts(text, "zh"):
            langlist.append(tmp["lang"])
            textlist.append(tmp["text"])
    elif language == "all_yue":
        for tmp in LangSegmenter.getTexts(text, "zh"):
            if tmp["lang"] == "zh":
                tmp["lang"] = "yue"
            langlist.append(tmp["lang"])
            textlist.append(tmp["text"])
    elif language == "all_ja":
        for tmp in LangSegmenter.getTexts(text, "ja"):
            langlist.append(tmp["lang"])
            textlist.append(tmp["text"])
    elif language == "all_ko":
        for tmp in LangSegmenter.getTexts(text, "ko"):
            langlist.append(tmp["lang"])
            textlist.append(tmp["text"])
    elif language == "en":
        langlist.append("en")
        textlist.append(text)
    elif language == "auto":
        for tmp in LangSegmenter.getTexts(text):
            langlist.append(tmp["lang"])
            textlist.append(tmp["text"])
    elif language == "auto_yue":
        for tmp in LangSegmenter.getTexts(text):
            if tmp["lang"] == "zh":
                tmp["lang"] = "yue"
            langlist.append(tmp["lang"])
            textlist.append(tmp["text"])
    else:
        for tmp in LangSegmenter.getTexts(text):
            if langlist:
                if (tmp["lang"] == "en" and langlist[-1] == "en") or (tmp["lang"] != "en" and langlist[-1] != "en"):
                    textlist[-1] += tmp["text"]
                    continue
            if tmp["lang"] == "en":
                langlist.append(tmp["lang"])
            else:
                # 因无法区别中日韩文汉字,以用户输入为准
                langlist.append(language)
            textlist.append(tmp["text"])
    return list(zip(langlist, textlist))


def _is_editable_seg(seg_text, lang, version):
    if lang == "yue":
        return True
    if lang != "zh" or version == "v1":
        return False
    return not any(s in seg_text for s in _ZH_SPECIAL)


def g2p_segment(seg_text, lang, version, pinyin_tokens=None, token_offset=0):
    """对单个语种片段做 G2P，返回统一结构。

    返回 dict:
        phones: list[str]           音素（symbols2 符号字符串，已做 UNK 替换）
        word2ph: list[int] | None
        norm_text: str
        used_tokens: int            本次消费的拼音音节槽位数（仅可编辑中文 > 0）
        units: list[dict] | None    可编辑中文时的逐字细节（chinese2.g2p_detail）
        editable: bool
    """
    if _is_editable_seg(seg_text, lang, version):
        if lang == "yue":
            norm_text = cantonese.text_normalize(seg_text)
            units = cantonese.g2p_detail(norm_text, jyutping_tokens=pinyin_tokens, token_offset=token_offset)
        else:
            norm_text = chinese2.text_normalize(seg_text)
            units = chinese2.g2p_detail(norm_text, pinyin_tokens=pinyin_tokens, token_offset=token_offset)
        phones = [p for u in units for p in u["phones"]]
        phones = ["UNK" if ph not in _SYMBOLS_V2 else ph for ph in phones]
        word2ph = [len(u["phones"]) for u in units]
        used = sum(1 for u in units if u["is_han"])
        return {
            "phones": phones,
            "word2ph": word2ph,
            "norm_text": norm_text,
            "used_tokens": used,
            "units": units,
            "editable": True,
        }

    phones, word2ph, norm_text = clean_text(seg_text, lang, version)
    phones = ["UNK" if ph not in _SYMBOLS_V2 else ph for ph in phones] if version != "v1" else phones
    return {
        "phones": phones,
        "word2ph": word2ph,
        "norm_text": norm_text,
        "used_tokens": 0,
        "units": None,
        "editable": False,
    }


def preview_text_chunks(chunks, lang_code, version, edit_tokens=None):
    """对切分后的文本块做 G2P 预览。

    chunks: [(chunk_index, chunk_text), ...]
    edit_tokens: None 表示自动读音；list[str] 表示按顺序覆盖汉字的读音。
    """
    result = {
        "segments": [],
        "total_han": 0,
        "poly_count": 0,
        "edited_count": 0,
        "edit_tokens": edit_tokens,
        "provided_tokens": len(edit_tokens) if edit_tokens is not None else None,
        "han_seen": 0,
        "error": "",
        "empty_input": len(chunks) == 0,
    }
    han_seen = 0
    for _chunk_idx, chunk in chunks:
        segs = split_lang_segments(chunk, lang_code)
        if not segs and chunk.strip():
            segs = [(lang_code, chunk)]
        for seg_lang, seg_text in segs:
            seg = {
                "lang": seg_lang,
                "text": seg_text,
                "norm_text": "",
                "units": None,
                "phones": [],
                "editable": False,
                "error": "",
            }
            try:
                res = g2p_segment(
                    seg_text,
                    seg_lang,
                    version,
                    pinyin_tokens=edit_tokens,
                    token_offset=han_seen if edit_tokens is not None else 0,
                )
            except Exception as exc:  # 前端预览不因单段失败而崩
                seg["error"] = f"{type(exc).__name__}: {exc}"
                result["segments"].append(seg)
                continue

            seg["norm_text"] = res["norm_text"]
            seg["phones"] = res["phones"]
            seg["editable"] = res["editable"]
            seg["units"] = res["units"]
            if res["editable"]:
                han_seen += res["used_tokens"]
                for u in res["units"]:
                    if not u["is_han"]:
                        continue
                    if u["poly"]:
                        result["poly_count"] += 1
                    if u["edited"]:
                        result["edited_count"] += 1
            result["segments"].append(seg)
    result["total_han"] = han_seen
    result["han_seen"] = han_seen
    return result


def auto_tokens_list(result):
    """按全局汉字顺序返回自动读音（编辑框/覆盖用）。"""
    out = []
    for seg in result["segments"]:
        for u in seg["units"] or []:
            if u["is_han"]:
                out.append(u["auto_token"])
    return out


def auto_tokens_text(result):
    """把预览结果里的自动读音拼成编辑框文本（仅可编辑中文汉字）。"""
    return " ".join(auto_tokens_list(result))


_CSS = """
<style>
.g2p-box{font-family:"Segoe UI","Microsoft YaHei",sans-serif;font-size:13px;line-height:1.5;color:#111827 !important;padding:4px 2px 2px 2px;}
.g2p-box *{box-sizing:border-box;}
.g2p-empty{color:#374151 !important;font-size:13px;background:#f3f4f6;border:1px dashed #9ca3af;border-radius:8px;padding:10px 12px;}
.g2p-seg-title{display:inline-block;font-size:12px;color:#1f2937 !important;background:#e5e7eb;border-radius:6px;padding:2px 9px;margin:8px 0 5px 0;font-weight:600;}
.g2p-list{background:#ffffff;border:1px solid #9ca3af;border-radius:8px;overflow:hidden;margin:0 0 8px 0;}
.g2p-row{display:grid;grid-template-columns:40px 44px 106px minmax(110px,1fr) minmax(150px,1.3fr) minmax(110px,1.1fr);
align-items:start;background:#ffffff;border-bottom:1px solid #d1d5db;}
.g2p-row:last-child{border-bottom:none;}
.g2p-row>div{padding:6px 8px;min-width:0;background:transparent;}
.g2p-row.g2p-head{background:#e5e7eb;border-bottom:1px solid #9ca3af;}
.g2p-row.g2p-head>div{color:#1f2937 !important;font-weight:700;font-size:12px;padding:6px 8px;}
.g2p-row.g2p-poly{background:#fff3bf;}
.g2p-row.g2p-edited{background:#d1fae5;}
.g2p-row.g2p-fuzzy{background:#ffedd5;}
.g2p-row.g2p-error{background:#fecaca;}
.g2p-row.g2p-punct{background:#f3f4f6;}
.g2p-idx{text-align:right;color:#374151 !important;font-variant-numeric:tabular-nums;}
.g2p-ch{font-size:17px;font-weight:700;color:#111827 !important;white-space:nowrap;}
.g2p-row.g2p-punct .g2p-ch{font-weight:500;color:#374151 !important;}
.g2p-py{font-weight:700;color:#0b4f9c !important;white-space:nowrap;font-size:13px;}
.g2p-py .g2p-py-lbl{color:inherit !important;}
.g2p-row.g2p-poly .g2p-py{color:#7c4a03 !important;}
.g2p-row.g2p-edited .g2p-py{color:#14532d !important;}
.g2p-row.g2p-error .g2p-py{color:#991b1b !important;text-decoration:line-through;}
.g2p-ph{font-family:Consolas,"Courier New",monospace;color:#374151 !important;font-size:12px;word-break:break-word;}
.g2p-cands{color:#4b5563 !important;font-size:12px;word-break:break-word;}
.g2p-row.g2p-poly .g2p-cands{color:#5c3b00 !important;}
.g2p-cands b{color:#7c2d12 !important;font-weight:700;}
.g2p-note{color:#7a2e00 !important;font-size:12px;word-break:break-word;}
.g2p-row.g2p-punct .g2p-py,.g2p-row.g2p-punct .g2p-cands,.g2p-row.g2p-punct .g2p-note{color:#4b5563 !important;}
.g2p-tag{display:inline-block;margin-left:5px;padding:0 5px;border-radius:4px;font-size:11px;font-weight:700;
background:#e5e7eb;color:#1f2937 !important;vertical-align:middle;line-height:1.5;}
.g2p-row.g2p-edited .g2p-tag{background:#166534;color:#ffffff !important;}
.g2p-row.g2p-poly .g2p-tag{background:#a16207;color:#ffffff !important;}
.g2p-row.g2p-fuzzy .g2p-tag{background:#c2410c;color:#ffffff !important;}
.g2p-row.g2p-error .g2p-tag{background:#b91c1c;color:#ffffff !important;}
.g2p-segrow{display:grid;grid-template-columns:40px minmax(140px,1.2fr) 64px minmax(180px,2.6fr);
align-items:start;background:#ffffff;border-bottom:1px solid #d1d5db;}
.g2p-segrow:last-child{border-bottom:none;}
.g2p-segrow>div{padding:6px 8px;min-width:0;background:transparent;}
.g2p-segrow .g2p-segtext{color:#111827 !important;font-size:13px;word-break:break-word;}
.g2p-phone{display:inline-block;margin:1px 2px;padding:1px 5px;font-size:12px;border-radius:4px;
background:#e5e7eb;color:#111827 !important;font-family:Consolas,"Courier New",monospace;}
.g2p-phone.g2p-unk{background:#fecaca;color:#991b1b !important;}
.g2p-status{font-size:13px;line-height:1.7;color:#111827 !important;background:#ffffff;border:1px solid #9ca3af;border-radius:8px;padding:6px 10px;}
.g2p-badge{display:inline-block;margin:0 6px 2px 0;padding:1px 8px;border-radius:10px;background:#dbeafe;color:#1e3a8a !important;
font-weight:600;font-size:12px;}
.g2p-badge.muted{background:#e5e7eb;color:#374151 !important;}
.g2p-warn{color:#5c3b00 !important;background:#fef3c7;border-left:3px solid #b45309;padding:3px 8px;margin-top:4px;font-size:12px;}
.g2p-err{color:#7f1d1d !important;background:#fee2e2;border-left:3px solid #b91c1c;padding:3px 8px;margin-top:4px;font-size:12px;}
</style>
"""


def _esc(s):
    return html.escape(str(s), quote=True)


def _head_row(lang="zh"):
    py_title = "当前粤拼" if lang == "yue" else "当前拼音"
    return (
        '<div class="g2p-row g2p-head">'
        f"<div>#</div><div>字</div><div>{py_title}</div><div>音素</div><div>多音字候选</div><div>说明</div>"
        "</div>"
    )


def _render_unit_rows(seg):
    rows = []
    han_no = 0
    for u in seg["units"]:
        if not u["is_han"]:
            rows.append(
                '<div class="g2p-row g2p-punct">'
                '<div class="g2p-idx"></div>'
                f'<div class="g2p-ch">{_esc(u["char"])}</div>'
                '<div class="g2p-py">—</div>'
                f'<div class="g2p-ph">{_esc(" ".join(u["phones"]))}</div>'
                '<div class="g2p-cands">—</div><div class="g2p-note"></div>'
                "</div>"
            )
            continue
        han_no += 1
        cls = "g2p-row"
        tags = []
        if u["error"]:
            cls += " g2p-error"
            tags.append('<span class="g2p-tag">无效</span>')
        elif u["edited"]:
            cls += " g2p-edited"
            tags.append('<span class="g2p-tag">已改</span>')
        elif u["poly"]:
            cls += " g2p-poly"
            tags.append('<span class="g2p-tag">多音</span>')
        if u["fuzzy"]:
            cls += " g2p-fuzzy"
            tags.append('<span class="g2p-tag">近似</span>')

        py_text = _esc(u["error_token"]) if u["error"] else _esc(u["token"])
        py_html = f'<span class="g2p-py-lbl">{py_text}</span>' + "".join(tags)

        if u["poly"]:
            toks = []
            for c in u["candidates"]:
                if c == u["token"]:
                    toks.append(f"<b>{_esc(c)}</b>")
                else:
                    toks.append(_esc(c))
            cands = " / ".join(toks)
        else:
            cands = "—"

        note = _esc(u["note"]) if u["note"] else ""
        rows.append(
            f'<div class="{cls}">'
            f'<div class="g2p-idx">{han_no}</div>'
            f'<div class="g2p-ch">{_esc(u["char"])}</div>'
            f'<div class="g2p-py">{py_html}</div>'
            f'<div class="g2p-ph">{_esc(" ".join(u["phones"]))}</div>'
            f'<div class="g2p-cands">{cands}</div>'
            f'<div class="g2p-note">{note}</div>'
            "</div>"
        )
    return "".join(rows)


def _render_phone_seg(seg):
    label = _LANG_LABEL.get(seg["lang"], seg["lang"])
    chips = []
    for ph in seg["phones"]:
        cls = "g2p-phone g2p-unk" if ph == "UNK" else "g2p-phone"
        chips.append(f'<span class="{cls}">{_esc(ph)}</span>')
    title = f'<div class="g2p-seg-title">[{_esc(label)}] 非中文片段，仅显示音素（不支持改拼音）</div>'
    row = (
        '<div class="g2p-segrow">'
        '<div class="g2p-idx">—</div>'
        f'<div class="g2p-segtext">{_esc(seg["text"])}</div>'
        f'<div class="g2p-py">{_esc(label)}</div>'
        f'<div class="g2p-ph">{"".join(chips)}</div>'
        "</div>"
    )
    return title + '<div class="g2p-list">' + row + "</div>"


def render_preview_html(result):
    """渲染 G2P 预览 HTML（列表：序号 / 字 / 当前拼音 / 音素 / 多音字候选 / 说明）。

    使用 div 网格而非 <table>，并逐项显式指定前景/背景色，避免被 Gradio 主题的
    prose 样式（尤其是暗色主题）覆盖导致对比度不足。
    """
    body = []
    if result.get("empty_input"):
        body.append(
            '<div class="g2p-empty">输入需要合成的文本后，这里会实时列出逐字读音与音素；'
            "可在下方编辑框修改读音（中文填拼音、粤语填粤拼）后再点「合成语音」。</div>"
        )
    else:
        for seg in result["segments"]:
            if seg["error"]:
                body.append(
                    '<div class="g2p-seg-title"><span class="g2p-status"><span class="g2p-err">'
                    f"G2P 失败：{_esc(seg['error'])}</span></span></div>"
                )
                continue
            if seg["editable"]:
                if not seg["units"]:
                    continue
                seg_label = "粤语（粤拼）" if seg["lang"] == "yue" else "中文"
                body.append(
                    f'<div class="g2p-seg-title">{seg_label} · 逐字列表（序号对应下方编辑框的音节顺序）</div>'
                )
                body.append(
                    '<div class="g2p-list">' + _head_row(seg["lang"]) + _render_unit_rows(seg) + "</div>"
                )
            else:
                body.append(_render_phone_seg(seg))
        if not body:
            body.append('<div class="g2p-empty">没有可转换的文本内容。</div>')
    return _CSS + '<div class="g2p-box not-prose">' + "".join(body) + "</div>"


def render_status_html(result):
    """渲染字数统计、音节数量校验、不规范拼写提示。"""
    if result.get("empty_input"):
        return _CSS + '<div class="g2p-box not-prose"><div class="g2p-status"></div></div>'
    badges = []
    editable_any = any(seg["editable"] for seg in result["segments"])
    if result["total_han"] > 0 or editable_any:
        badges.append(f'<span class="g2p-badge">汉字 {result["total_han"]} 个</span>')
        badges.append(f'<span class="g2p-badge">多音字 {result["poly_count"]} 个</span>')
        badges.append(
            f'<span class="g2p-badge{" muted" if result["edited_count"] == 0 else ""}">已改读音 {result["edited_count"]} 个</span>'
        )
    provided = result["provided_tokens"]
    expected = result["total_han"]
    warnings = []
    errors = []
    if provided is not None and provided != expected:
        if provided < expected:
            warnings.append(
                f"编辑框只有 {provided} 个音节，文本需要 {expected} 个：缺少的 {expected - provided} 个汉字将使用自动读音。"
            )
        else:
            warnings.append(
                f"编辑框有 {provided} 个音节，文本只需要 {expected} 个：多余的 {provided - expected} 个音节在合成时会被忽略。"
            )
    order = 0
    for seg in result["segments"]:
        for u in seg["units"] or []:
            if not u["is_han"]:
                continue
            order += 1
            if u["error"]:
                errors.append(
                    f'第 {order} 字「{u["char"]}」：拼音 "{u["error_token"]}" 无法解析（{u["note"]}），'
                    f'合成时将回退自动读音 "{u["auto_token"]}"。'
                )
            elif u["edited"] and u["note"]:
                warnings.append(f'第 {order} 字「{u["char"]}」→ {u["token"]}（{u["note"]}）。')

    status_bits = "".join(badges)
    if not badges and not warnings and not errors:
        status_bits = '<span class="g2p-badge muted">无汉字可改拼音（仅中文/粤语支持改读音）</span>'
    notes_html = ""
    if warnings:
        notes_html += "".join(f'<div class="g2p-warn">⚠ {_esc(w)}</div>' for w in warnings)
    if errors:
        notes_html += "".join(f'<div class="g2p-err">✗ {_esc(e)}</div>' for e in errors)
    return _CSS + f'<div class="g2p-box not-prose"><div class="g2p-status">{status_bits}{notes_html}</div></div>'


# ---------------------------------------------------------------------------
# 分页逐字表（每页最多 10 字）
# 列：字 | 标准拼写 | 标准音素 | 修改后的拼写（可改） | 修改后的音素 | 声调（调类）
# ---------------------------------------------------------------------------
PAGE_SIZE = 10
TABLE_HEADERS = ["字", "标准拼写", "标准音素", "修改后的拼写", "修改后的音素", "声调（调类）"]

_MANDARIN_TONE_NAMES = {"1": "阴平", "2": "阳平", "3": "上声", "4": "去声", "5": "轻声"}
_YUE_TONE_NAMES = {"1": "阴平", "2": "阴上", "3": "阴去", "4": "阳平", "5": "阳上", "6": "阳去"}
_YUE_CHECKED_NAMES = {"1": "上阴入", "3": "中阴入", "6": "阳入"}


def tone_category(token, lang="zh"):
    """返回声调（调类）文本。

    普通话 1-5：阴平 / 阳平 / 上声 / 去声 / 轻声；
    粤语 1-6：阴平 / 阴上 / 阴去 / 阳平 / 阳上 / 阳去；
    粤语只有六调，入声由入声韵尾（-p/-t/-k）判断：1 上阴入、3 中阴入、6 阳入。
    """
    tok = (token or "").strip().lower()
    m = re.search(r"([0-9])$", tok)
    if not m:
        return "—"
    d = m.group(1)
    if lang == "yue":
        base = tok[: m.start()]
        if base.endswith(("p", "t", "k")):
            name = _YUE_CHECKED_NAMES.get(d)
            if name:
                return f"{name}（{d}）"
            base_name = _YUE_TONE_NAMES.get(d, "")
            return f"{base_name}（{d}，入声尾）" if base_name else "—"
        name = _YUE_TONE_NAMES.get(d)
        return f"{name}（{d}）" if name else "—"
    name = _MANDARIN_TONE_NAMES.get(d)
    return f"{name}（{d}）" if name else "—"


def han_units(result):
    """按全局顺序返回可编辑汉字单元 [(seg_lang, unit), ...]。"""
    out = []
    for seg in result["segments"]:
        if not seg.get("editable"):
            continue
        for u in seg["units"] or []:
            if u["is_han"]:
                out.append((seg["lang"], u))
    return out


def build_table_rows(result, page=0, page_size=PAGE_SIZE):
    """构造当前页的 6 列表格数据，返回 (rows, info)。"""
    units = han_units(result)
    total = len(units)
    pages = (total + page_size - 1) // page_size if total else 0
    try:
        page = int(page)
    except Exception:
        page = 0
    page = 0 if pages == 0 else max(0, min(page, pages - 1))
    rows = []
    if pages:
        for lang, u in units[page * page_size : (page + 1) * page_size]:
            std_py = u.get("auto_token") or ""
            std_ph = " ".join(u.get("auto_phones") or [])
            if u.get("error"):
                mod_py = u.get("error_token") or ""
                mod_ph = "✗ 无法解析"
                tone = "—"
            else:
                mod_py = u.get("token") or ""
                mod_ph = " ".join(u.get("phones") or [])
                tone = tone_category(mod_py, lang)
            rows.append(
                [str(u.get("char", "")), str(std_py), str(std_ph), str(mod_py), str(mod_ph), str(tone)]
            )
    info = {"page": page, "pages": pages, "total": total, "page_size": page_size}
    return rows, info


def build_page_view(result, page=0, page_size=PAGE_SIZE):
    """构造当前页的逐字视图（含多音字候选下拉用数据），返回 (view_rows, info)。"""
    units = han_units(result)
    total = len(units)
    pages = (total + page_size - 1) // page_size if total else 0
    try:
        page = int(page)
    except Exception:
        page = 0
    page = 0 if pages == 0 else max(0, min(page, pages - 1))
    view = []
    if pages:
        for lang, u in units[page * page_size : (page + 1) * page_size]:
            std_py = u.get("auto_token") or ""
            std_ph = " ".join(u.get("auto_phones") or [])
            err = bool(u.get("error"))
            if err:
                mod_py = u.get("error_token") or ""
                mod_ph = "✗ 无法解析"
                tone = "—"
            else:
                mod_py = u.get("token") or ""
                mod_ph = " ".join(u.get("phones") or [])
                tone = tone_category(mod_py, lang)
            cands = [str(c) for c in (u.get("candidates") or []) if str(c)]
            if not cands and std_py:
                cands = [std_py]
            dd_value = mod_py if (not err and mod_py in cands) else None
            view.append(
                {
                    "char": str(u.get("char", "")),
                    "std_py": str(std_py),
                    "std_ph": str(std_ph),
                    "mod_py": str(mod_py),
                    "mod_ph": str(mod_ph),
                    "tone": str(tone),
                    "cands": cands,
                    "dd_value": dd_value,
                    "edited": bool(u.get("edited")),
                    "error": err,
                    "poly": bool(u.get("poly")),
                }
            )
    info = {"page": page, "pages": pages, "total": total, "page_size": page_size}
    return view, info


def page_label(info):
    if not info or info.get("pages", 0) == 0:
        return "第 0 / 0 页 · 共 0 字（每页最多 %d 字）" % PAGE_SIZE
    return "第 %d / %d 页 · 共 %d 字（每页最多 %d 字）" % (
        info["page"] + 1,
        info["pages"],
        info.get("total", 0),
        info.get("page_size", PAGE_SIZE),
    )


def render_extra_html(result):
    """非中文/不可改音片段（英文、日文等）的音素展示；没有则返回空串。"""
    parts = []
    for seg in result["segments"]:
        if seg.get("editable"):
            continue
        if seg.get("error"):
            parts.append(f'<div class="g2p-err">G2P 失败：{_esc(seg["error"])}</div>')
        elif seg.get("phones"):
            parts.append(_render_phone_seg(seg))
    if not parts:
        return ""
    return _CSS + '<div class="g2p-box not-prose">' + "".join(parts) + "</div>"
