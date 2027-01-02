# -*- coding: utf-8 -*-
"""G2P 预览面板（分页 + 直接修改 + 多音字候选下拉）的 Gradio 组件与回调。

主推理页（inference_webui）与并行推理页（inference_webui_fast）共用。
每页最多 10 个汉字；列：字 | 标准拼写 | 标准音素 | 修改后的拼写（可改） | 多音字候选（下拉） |
修改后的音素 | 声调（调类）。修改后点「合成语音」按修改后的读音合成。
"""

import html
import traceback
from functools import partial

import gradio as gr

from text import g2p_preview as _gp
from text.pinyin_tools import split_edit_tokens

PAGE_SIZE = _gp.PAGE_SIZE

_G2P_LABEL_FALLBACK = {
    "中文": "all_zh",
    "英文": "en",
    "日文": "all_ja",
    "粤语": "all_yue",
    "韩文": "all_ko",
    "中英混合": "zh",
    "日英混合": "ja",
    "粤英混合": "yue",
    "韩英混合": "ko",
    "多语种混合": "auto",
    "多语种混合(粤语)": "auto_yue",
}

_CSS = """
<style>
.g2p-cellrow{display:flex;align-items:center;gap:6px;font-size:13px;line-height:1.4;
color:var(--body-text-color,#111827) !important;min-height:40px;white-space:nowrap;overflow:hidden;}
.g2p-cellrow span{color:inherit !important;}
.g2p-ch-big{font-size:18px;font-weight:700;flex:0 0 34px;width:34px;text-align:center;}
.g2p-std-py{font-weight:600;flex:0 0 82px;width:82px;display:inline-block;overflow:hidden;text-overflow:ellipsis;}
.g2p-std-ph{font-family:Consolas,"Courier New",monospace;font-size:12px;flex:1 1 auto;overflow:hidden;text-overflow:ellipsis;display:inline-block;opacity:.92;}
.g2p-mod-ph{font-family:Consolas,"Courier New",monospace;font-size:12px;flex:0 0 140px;width:140px;overflow:hidden;text-overflow:ellipsis;display:inline-block;}
.g2p-tone{font-size:12px;flex:0 0 108px;width:108px;overflow:hidden;text-overflow:ellipsis;display:inline-block;}
.g2p-row-line{padding:0 !important;gap:6px !important;align-items:center !important;}
.g2p-head-line{font-weight:700;}
</style>
"""


def _lang_code(text_language_label, dict_language):
    if isinstance(dict_language, dict) and text_language_label in dict_language:
        return dict_language[text_language_label]
    return _G2P_LABEL_FALLBACK.get(text_language_label, text_language_label)


def _err_html(exc):
    msg = f"{type(exc).__name__}: {exc}"
    return (
        '<div class="g2p-box not-prose"><div class="g2p-status"><span class="g2p-err">G2P 预览失败：'
        + html.escape(msg)
        + "</span></div></div>"
    )


def _esc(s):
    return html.escape(str(s), quote=True)


def _std_html(r):
    if not r:
        return ""
    return (
        '<div class="g2p-cellrow">'
        f'<span class="g2p-ch-big">{_esc(r["char"])}</span>'
        f'<span class="g2p-std-py">{_esc(r["std_py"])}</span>'
        f'<span class="g2p-std-ph">{_esc(r["std_ph"])}</span>'
        "</div>"
    )


def _mod_html(r):
    if not r:
        return ""
    return (
        '<div class="g2p-cellrow">'
        f'<span class="g2p-mod-ph">{_esc(r["mod_ph"])}</span>'
        f'<span class="g2p-tone">{_esc(r["tone"])}</span>'
        "</div>"
    )


def _dd_updates(r):
    """返回多音字候选下拉的更新。"""
    choices = list(r["cands"]) if r and r.get("cands") else []
    return gr.update(choices=choices, value=(r.get("dd_value") if r else None), interactive=len(choices) > 1)


def create_panel():
    """在 Gradio Blocks 上下文内创建预览面板组件，返回 dict。"""
    with gr.Group():
        gr.HTML(_CSS)
        gr.Markdown(
            "### G2P 实时预览（每页最多 10 字；可直接改「修改后的拼写」或用「多音字候选」下拉，改完点「合成语音」）"
        )
        gr.Markdown(
            "声调（调类）：普通话 1 阴平、2 阳平、3 上声、4 去声、5 轻声；"
            "粤语 1 阴平、2 阴上、3 阴去、4 阳平、5 阳上、6 阳去；"
            "粤语只有六调，入声由入声韵尾（-p/-t/-k）判断：1 上阴入、3 中阴入、6 阳入。"
        )
        with gr.Row(elem_classes="g2p-head-line"):
            with gr.Column(scale=5, min_width=120):
                gr.Markdown("**字 ｜ 标准拼写 ｜ 标准音素**")
            with gr.Column(scale=3, min_width=80):
                gr.Markdown("**修改后的拼写**")
            with gr.Column(scale=3, min_width=80):
                gr.Markdown("**多音字候选**")
            with gr.Column(scale=4, min_width=100):
                gr.Markdown("**修改后的音素 ｜ 声调（调类）**")
        rows = []
        for _i in range(PAGE_SIZE):
            with gr.Row(elem_classes="g2p-row-line"):
                with gr.Column(scale=5, min_width=120):
                    std = gr.HTML(value="", visible=False)
                with gr.Column(scale=3, min_width=80):
                    tb = gr.Textbox(
                        value="",
                        show_label=False,
                        container=False,
                        placeholder="输入拼音/粤拼",
                        lines=1,
                        max_lines=1,
                        interactive=True,
                        visible=False,
                    )
                with gr.Column(scale=3, min_width=80):
                    dd = gr.Dropdown(
                        choices=[],
                        value=None,
                        show_label=False,
                        container=False,
                        allow_custom_value=False,
                        filterable=False,
                        interactive=True,
                        visible=False,
                    )
                with gr.Column(scale=4, min_width=100):
                    mod = gr.HTML(value="", visible=False)
            rows.append({"std": std, "text": tb, "dd": dd, "mod": mod})
        with gr.Row():
            prev_btn = gr.Button("上一页", size="sm")
            with gr.Column(scale=1):
                page_md = gr.Markdown("第 0 / 0 页 · 共 0 字（每页最多 10 字）")
            next_btn = gr.Button("下一页", size="sm")
        extra_html = gr.HTML(value="")
        status_html = gr.HTML(value=_gp.render_status_html(_gp.preview_text_chunks([], "all_zh", "v2")))
        g2p_edit = gr.Textbox(value="", visible=False, elem_id="g2p_edit_tokens")
        page_state = gr.State(0)
    return {
        "rows": rows,
        "prev": prev_btn,
        "next": next_btn,
        "page_md": page_md,
        "extra": extra_html,
        "status": status_html,
        "edit": g2p_edit,
        "page_state": page_state,
    }


def wire_panel(panel, text_comp, lang_comp, version_getter, dict_getter):
    """把面板回调接到目标文本/语种输入组件，返回 panel（含 refresh / outputs）。"""
    rows = panel["rows"]
    full_outputs = []
    for r in rows:
        full_outputs.extend([r["std"], r["text"], r["dd"], r["mod"]])
    full_outputs.extend([panel["page_md"], panel["status"], panel["extra"], panel["page_state"], panel["edit"]])

    def _res(text, lang_label, tokens):
        lang_code = _lang_code(lang_label, dict_getter())
        ver = version_getter()
        if not text or not str(text).strip():
            return _gp.preview_text_chunks([], lang_code, ver, edit_tokens=tokens)
        return _gp.preview_text_chunks([(0, str(text))], lang_code, ver, edit_tokens=tokens)

    def _pack_full(view, info, res, tokens_text):
        ups = []
        for i in range(PAGE_SIZE):
            r = view[i] if i < len(view) else None
            if r is None:
                ups.extend([gr.update(visible=False)] * 4)
            else:
                ups.append(gr.update(value=_std_html(r), visible=True))
                ups.append(gr.update(value=r["mod_py"], visible=True))
                ups.append(
                    gr.update(
                        choices=list(r["cands"]),
                        value=r["dd_value"],
                        interactive=len(r["cands"]) > 1,
                        visible=True,
                    )
                )
                ups.append(gr.update(value=_mod_html(r), visible=True))
        ups.extend(
            [
                gr.update(value=_gp.page_label(info)),
                gr.update(value=_gp.render_status_html(res)),
                gr.update(value=_gp.render_extra_html(res)),
                info["page"],
                tokens_text,
            ]
        )
        return ups

    def auto(text, lang_label):
        try:
            res = _res(text, lang_label, None)
            tokens = _gp.auto_tokens_text(res)
            view, info = _gp.build_page_view(res, 0)
            return _pack_full(view, info, res, tokens)
        except Exception as exc:
            traceback.print_exc()
            return [gr.update()] * (4 * PAGE_SIZE) + [
                gr.update(value=_gp.page_label(None)),
                gr.update(value=_err_html(exc)),
                gr.update(value=""),
                0,
                "",
            ]

    def _current_tokens(tokens_text, auto_tokens):
        cur = split_edit_tokens(tokens_text) if tokens_text else []
        if len(cur) != len(auto_tokens):
            cur = list(auto_tokens)
        return cur

    def on_row_text(local_idx, value, text, lang_label, page_no, tokens_text):
        """单行「修改后的拼写」输入：更新该字读音并重算。"""
        try:
            res0 = _res(text, lang_label, None)
            auto_tokens = _gp.auto_tokens_list(res0)
            total = len(auto_tokens)
            cur = _current_tokens(tokens_text, auto_tokens)
            try:
                page = int(page_no or 0)
            except Exception:
                page = 0
            page = 0 if total == 0 else max(0, min(page, (total + PAGE_SIZE - 1) // PAGE_SIZE - 1))
            gidx = page * PAGE_SIZE + int(local_idx)
            if gidx >= total:
                return [gr.update(), gr.update(), gr.update(), gr.update(), tokens_text]
            val = "" if value is None else str(value).strip()
            cur[gidx] = val if val else auto_tokens[gidx]
            tokens_text2 = " ".join(cur)
            res = _res(text, lang_label, split_edit_tokens(tokens_text2))
            view, info = _gp.build_page_view(res, page)
            r = view[int(local_idx)] if int(local_idx) < len(view) else None
            return [
                _dd_updates(r),
                gr.update(value=_mod_html(r)),
                gr.update(value=_gp.render_status_html(res)),
                gr.update(value=_gp.render_extra_html(res)),
                tokens_text2,
            ]
        except Exception as exc:
            traceback.print_exc()
            return [gr.update(), gr.update(), gr.update(value=_err_html(exc)), gr.update(value=""), tokens_text]

    def on_row_select(local_idx, selected, text, lang_label, page_no, tokens_text):
        """多音字候选下拉选择：写回该行拼音并重算。"""
        try:
            if selected is None or str(selected).strip() == "":
                return [gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), tokens_text]
            res0 = _res(text, lang_label, None)
            auto_tokens = _gp.auto_tokens_list(res0)
            total = len(auto_tokens)
            cur = _current_tokens(tokens_text, auto_tokens)
            try:
                page = int(page_no or 0)
            except Exception:
                page = 0
            page = 0 if total == 0 else max(0, min(page, (total + PAGE_SIZE - 1) // PAGE_SIZE - 1))
            gidx = page * PAGE_SIZE + int(local_idx)
            if gidx >= total:
                return [gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), tokens_text]
            if str(selected).strip() == cur[gidx]:
                # 已是该读音（含程序化回填触发的 change）：不重复刷新，避免事件循环
                return [gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), tokens_text]
            cur[gidx] = str(selected).strip()
            tokens_text2 = " ".join(cur)
            res = _res(text, lang_label, split_edit_tokens(tokens_text2))
            view, info = _gp.build_page_view(res, page)
            r = view[int(local_idx)] if int(local_idx) < len(view) else None
            return [
                gr.update(value=(r["mod_py"] if r else str(selected))),
                gr.update(value=_mod_html(r)),
                _dd_updates(r),
                gr.update(value=_gp.render_status_html(res)),
                gr.update(value=_gp.render_extra_html(res)),
                tokens_text2,
            ]
        except Exception as exc:
            traceback.print_exc()
            return [gr.update(), gr.update(), gr.update(value=_err_html(exc)), gr.update(value=""), gr.update(), tokens_text]

    def _page_step(delta, page_no, text, lang_label, tokens_text):
        try:
            toks = split_edit_tokens(tokens_text) if tokens_text else None
            res = _res(text, lang_label, toks)
            view0, info0 = _gp.build_page_view(res, page_no)
            pages = info0["pages"]
            cur = info0["page"]
            target = 0 if pages == 0 else max(0, min(cur + delta, pages - 1))
            view, info = _gp.build_page_view(res, target)
            return _pack_full(view, info, res, tokens_text or "")
        except Exception as exc:
            traceback.print_exc()
            return [gr.update()] * (4 * PAGE_SIZE) + [
                gr.update(value=_gp.page_label(None)),
                gr.update(value=_err_html(exc)),
                gr.update(value=""),
                0,
                tokens_text or "",
            ]

    panel["refresh"] = auto
    panel["outputs"] = full_outputs
    panel["on_row_text"] = on_row_text
    panel["on_row_select"] = on_row_select
    panel["page_step"] = _page_step

    text_comp.input(
        fn=auto,
        inputs=[text_comp, lang_comp],
        outputs=full_outputs,
        trigger_mode="always_last",
        show_progress="hidden",
    )
    text_comp.change(
        fn=auto,
        inputs=[text_comp, lang_comp],
        outputs=full_outputs,
        trigger_mode="always_last",
        show_progress="hidden",
    )
    lang_comp.change(
        fn=auto,
        inputs=[text_comp, lang_comp],
        outputs=full_outputs,
        trigger_mode="always_last",
        show_progress="hidden",
    )
    for i, r in enumerate(rows):
        r["text"].input(
            fn=partial(on_row_text, i),
            inputs=[r["text"], text_comp, lang_comp, panel["page_state"], panel["edit"]],
            outputs=[r["dd"], r["mod"], panel["status"], panel["extra"], panel["edit"]],
            trigger_mode="always_last",
            show_progress="hidden",
        )
        r["dd"].change(
            fn=partial(on_row_select, i),
            inputs=[r["dd"], text_comp, lang_comp, panel["page_state"], panel["edit"]],
            outputs=[r["text"], r["mod"], r["dd"], panel["status"], panel["extra"], panel["edit"]],
            trigger_mode="always_last",
            show_progress="hidden",
        )
    panel["prev"].click(
        fn=lambda page_no, text, lang_label, tokens_text: _page_step(-1, page_no, text, lang_label, tokens_text),
        inputs=[panel["page_state"], text_comp, lang_comp, panel["edit"]],
        outputs=full_outputs,
        show_progress="hidden",
    )
    panel["next"].click(
        fn=lambda page_no, text, lang_label, tokens_text: _page_step(1, page_no, text, lang_label, tokens_text),
        inputs=[panel["page_state"], text_comp, lang_comp, panel["edit"]],
        outputs=full_outputs,
        show_progress="hidden",
    )
    return panel
