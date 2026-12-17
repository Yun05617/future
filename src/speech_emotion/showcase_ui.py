"""Full-page local chat workspace for the competition showcase."""

from functools import wraps
from html import escape
import json
import logging
import math
from pathlib import Path
import re
from urllib.parse import quote

import gradio as gr

from speech_emotion.chat_memory import Conversation, ConversationStore
from speech_emotion.emotion_labels import LABEL_TEXT, emotion_tendency_text
from speech_emotion.personal_demo_ui import (
    EMOTION_CHOICES,
    KNOWN_SPEAKERS,
    SUPPORTED_AUDIO_UPLOAD_TYPES,
    WORKSPACE,
    _SERVICES,
    _save_combined_correction,
    _update_corrected_models,
)
from speech_emotion.ollama_client import OllamaClient
from speech_emotion.reply_speech import ReplySpeechError, synthesize_reply
from speech_emotion.showcase_chat import run_showcase_chat_turn, traditional_chat_history
from speech_emotion.speaker_identity import UNKNOWN_SPEAKER
from speech_emotion.traditional_chinese import to_traditional_chinese


_ALL_SPEAKERS = "全部使用者"
logger = logging.getLogger(__name__)
_STORE = ConversationStore(WORKSPACE.root.parent)
_CHARACTER_ROOT = Path(__file__).resolve().parents[2] / "assets" / "characters2d"
CHARACTER_ASSETS = {
    "姜昀廷": {"slug": "jiang-yunting", "voice_gender": "female"},
    "紀律廷": {"slug": "ji-luting", "voice_gender": "female"},
    "趙科翰": {"slug": "zhao-kehan", "voice_gender": "female"},
    "莊媗丞": {"slug": "zhuang-hsuancheng", "voice_gender": "male"},
    UNKNOWN_SPEAKER: {"slug": "unknown-user", "voice_gender": "male"},
}
for _character in CHARACTER_ASSETS.values():
    _slug = _character.pop("slug")
    _character.update({
        "base": _CHARACTER_ROOT / f"{_slug}.png",
        "talk": _CHARACTER_ROOT / f"{_slug}-talk.png",
        "blink": _CHARACTER_ROOT / f"{_slug}-blink.png",
    })

_UI = Path(__file__).with_name("showcase")
_QUARTZ = _CHARACTER_ROOT.parent / "quartz-white.webp"
_FONT_TC = _QUARTZ.parent / "fonts" / "NotoSansTC" / "NotoSansTC-Variable.woff2"
_GLASS_MODULE = _UI / "vendor" / "liquid-glass" / "renderer.js"


def _asset(name: str) -> str:
    return (_UI / name).read_text(encoding="utf-8")


def _asset_url(path: Path) -> str:
    return "/gradio_api/file=" + quote(path.as_posix(), safe="/:")


COMPANION_HEADER_CSS = _asset("companion.css")
COMPANION_HEADER_JS = "\n".join(
    _asset(name) for name in ("companion.js", "interactions.js", "optics.js", "liquid.js")
).replace("@glass_renderer", _asset_url(_GLASS_MODULE))
SHOWCASE_CSS = (
    _asset("glass.css")
    .replace("@quartz", _asset_url(_QUARTZ))
    .replace("@font_tc", _asset_url(_FONT_TC))
)
BROWSER_RECORDER_DOCUMENT = _asset("recorder.html")
BROWSER_RECORDER_HTML = (
    '<iframe id="browser-recorder-frame" title="語音輸入" allow="microphone" '
    f'srcdoc="{escape(BROWSER_RECORDER_DOCUMENT, quote=True)}"></iframe>'
)


COMPANION_START_JS = """(message, microphone, upload, history, conversationId, query, speakerFilter) => {
    window.dispatchEvent(new CustomEvent('companion-turn-start', {detail:{voice:Boolean(microphone || upload)}}));
    return [message, microphone, upload, history, conversationId, query, speakerFilter];
}"""
COMPANION_RESET_JS = """() => {
    window.dispatchEvent(new Event('companion-speech-reset'));
    return [];
}"""
COMPANION_SPEECH_JS = """(file) => {
    window.dispatchEvent(new CustomEvent('companion-speech-ready', {detail:{file}}));
    return [];
}"""


TURN_DONE_JS = """(error) => {
    window.dispatchEvent(new CustomEvent('turn-done', {detail:{error}}));
    return [];
}"""


def _attachment_js(source: str) -> str:
    return """(file) => {
        window.dispatchEvent(new CustomEvent('attachment-change', {detail:{file, source:'@source'}}));
        return [];
    }""".replace("@source", source)


def _fragment(name: str, elem_id: str) -> gr.HTML:
    return gr.HTML(_asset(name + ".html"), elem_id=elem_id, apply_default_css=False)


def _reading(label, value, icon, elem_id):
    return gr.HTML(_metric(label, value, icon), elem_id=elem_id, apply_default_css=False, min_width=0)


def _companion_header() -> str:
    """Build the layered five-character companion stage."""
    asset_paths = [character[state] for character in CHARACTER_ASSETS.values() for state in ("base", "talk", "blink")]
    missing = [path for path in asset_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing 2D character assets: {', '.join(map(str, missing))}")
    gr.set_static_paths(paths=[*asset_paths, _QUARTZ, _GLASS_MODULE, _FONT_TC])
    config = {
        name: {state: _asset_url(character[state]) for state in ("base", "talk", "blink")}
        for name, character in CHARACTER_ASSETS.items()
    }
    default = config["未知使用者"]
    encoded_config = escape(json.dumps(config, ensure_ascii=False), quote=True)
    header = _asset("toolbar.html").replace("@config", encoded_config)
    for state, url in default.items():
        header = header.replace("@" + state, escape(url, quote=True))
    return header


def _history_choices(query: str = "", speaker: str = _ALL_SPEAKERS) -> list[tuple[str, str]]:
    selected_speaker = None if speaker == _ALL_SPEAKERS else speaker
    conversations = _STORE.search_conversations(query or "", selected_speaker)
    return [(to_traditional_chinese(f"{item.speaker} · {item.title or '新對話'}"), item.id) for item in conversations]


def _history_selection(query: str, speaker: str, current_id: str | None):
    choices = _history_choices(query, speaker)
    selected = current_id if any(value == current_id for _, value in choices) else None
    return gr.update(choices=choices, value=selected)


def _confidence_status(classifier_scores: dict | None) -> str:
    """Display classifier support only, including rejected identity candidates."""
    if not isinstance(classifier_scores, dict) or not classifier_scores:
        return "信心度：—"
    values = list(classifier_scores.values())
    if not all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(value) and 0 <= value <= 1
        for value in values
    ):
        return "信心度：—"
    return f"信心度：{max(values):.2%}"


def _analysis_record(record_id: object) -> dict:
    if not isinstance(record_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", record_id):
        return {}
    path = WORKSPACE.root / "05_完整分析紀錄" / "records" / f"{record_id}.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _conversation_status(conversation: Conversation) -> tuple[str, str, str, str]:
    latest_turn = conversation.voice_turns[-1] if conversation.voice_turns else {}
    record = _analysis_record(latest_turn.get("record_id"))
    emotion = record.get("emotion")
    scores = emotion.get("scores") if isinstance(emotion, dict) else None
    emotion_text = emotion_tendency_text(latest_turn.get("emotion"), scores)
    identity = record.get("identity")
    classifier_scores = identity.get("classifier_scores") if isinstance(identity, dict) else None
    if isinstance(emotion, dict):
        if "model_emotion" in emotion and emotion.get("emotion") in LABEL_TEXT:
            emotion_text = LABEL_TEXT[emotion["emotion"]] + "（已更正）"
        if emotion.get("speaker_corrected"):
            classifier_scores = None
    transcript = to_traditional_chinese(str(latest_turn.get("transcript") or "尚未分析語音。"))
    return (
        f"目前使用者：{conversation.speaker}", f"聲音情緒（模型判斷）：{emotion_text}",
        _confidence_status(classifier_scores), transcript,
    )


def _new_chat(query: str, speaker_filter: str):
    return (
        [], "", "目前使用者：未知使用者", "聲音情緒（模型判斷）：未分析", "信心度：—", "尚未分析語音。", "", None,
        UNKNOWN_SPEAKER, gr.update(choices=_history_choices(query, speaker_filter), value=None),
    )


def _load_chat(conversation_id: str | None, query: str, speaker_filter: str):
    conversation = _STORE.load_conversation(conversation_id or "")
    if conversation is None:
        return _new_chat(query, speaker_filter)
    # Older versions saved a correction to the analysis only. Restore it on display.
    for turn in conversation.voice_turns:
        rid = turn.get("record_id")
        saved = _analysis_record(rid).get("transcript") if rid else None
        if isinstance(saved, dict) and saved.get("corrected_text"):
            _STORE.apply_voice_edit(conversation, rid, conversation.speaker, turn.get("emotion"),
                                    to_traditional_chinese(saved["corrected_text"]))
    user_status, emotion_status, confidence_status, transcript = _conversation_status(conversation)
    latest_turn = conversation.voice_turns[-1] if conversation.voice_turns else {}
    record_id = latest_turn.get("record_id") or ""
    if not isinstance(record_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", record_id):
        record_id = ""
    return (
        traditional_chat_history(conversation.messages), "", user_status, emotion_status, confidence_status, transcript, record_id, conversation.id,
        conversation.speaker, _history_selection(query, speaker_filter, conversation.id),
    )


def _delete_chat(conversation_id: str | None, query: str, speaker_filter: str):
    """Delete the selected history item and reset the chat view."""
    deleted = _STORE.delete_conversation(conversation_id or "")
    message = "已刪除選取的歷史對話。" if deleted else "請先選取要刪除的歷史對話。"
    return (
        [], message, "目前使用者：未知使用者", "聲音情緒（模型判斷）：未分析", "信心度：—", "尚未分析語音。", "", None,
        UNKNOWN_SPEAKER, gr.update(choices=_history_choices(query, speaker_filter), value=None),
    )


def _play_reply(request: tuple[str, str] | None):
    if request is None:
        return None, gr.skip()
    text, character_name = request
    character = CHARACTER_ASSETS.get(character_name, CHARACTER_ASSETS[UNKNOWN_SPEAKER])
    try:
        audio_path = synthesize_reply(
            text, character["voice_gender"], WORKSPACE.root / "06_聊天整合" / "回覆語音",
        )
        # WAV bytes can be played directly without Gradio probing the file with FFprobe.
        wav_bytes = audio_path.read_bytes()
    except ReplySpeechError as error:
        return None, str(error)
    except OSError:
        logger.exception("Could not read generated reply audio")
        return None, "無法讀取本機回覆語音。"
    return wav_bytes, ""


def _run_turn(message, microphone, upload, history, conversation_id, query, speaker_filter):
    try:
        result = run_showcase_chat_turn(
            message, microphone, upload, history or [], WORKSPACE, _SERVICES, OllamaClient(),
            conversation_id=conversation_id, store=_STORE,
        )
    except PermissionError:
        logger.exception("Chat service cannot access recording or conversation storage")
        return (
            history or [],
            "目前服務沒有權限存取錄音或對話資料。請從檔案總管雙擊「啟動全部_Windows.bat」，"
            "看到 Ready 後使用 http://127.0.0.1:7862/。本次錄音尚未完成分析。",
            "目前使用者：未知使用者", "聲音情緒（模型判斷）：未分析",
            "信心度：—", "尚未分析語音。", "", conversation_id, UNKNOWN_SPEAKER,
            gr.update(), microphone, upload, None,
        )
    analysis = result.analysis
    transcript = analysis.transcript.effective_text if analysis and analysis.transcript else "尚未分析語音。"
    record_id = analysis.record_id if analysis and (microphone or upload) else ""
    speaker = result.user_status.removeprefix("目前使用者：")
    confidence_status = _confidence_status(
        analysis.identity.classifier_scores if analysis and analysis.identity else None
    )
    reply = result.history[-1] if result.history and not result.error else {}
    speech_request = (reply["content"], speaker) if (
        reply.get("role") == "assistant" and reply.get("content", "").strip()
    ) else None
    return (
        result.history, result.error or "", result.user_status, result.emotion_status, confidence_status, transcript, record_id,
        result.conversation_id, speaker, _history_selection(query, speaker_filter, result.conversation_id),
        None, None, speech_request,
    )


def _metric(label: str, status: str, icon: str) -> str:
    """Keep the model's existing display values separate from layout and icons."""
    value = status.partition("：")[2] or status or "—"
    return (
        f'<div class="metric"><svg aria-hidden="true"><use href="#i-{icon}"/></svg>'
        f'<span><span class="metric-label">{label}</span>'
        f'<span class="metric-reading">{escape(value)}</span></span></div>'
    )


def _analysis_view(record_id: str, emotion_status: str):
    """Use the selected recording's persisted scores, never a chat response."""
    stored = _analysis_record(record_id)
    result = stored.get("emotion")
    scores = result.get("scores") if isinstance(result, dict) else None
    rows = []
    predicted = next((key for key, name in LABEL_TEXT.items() if name + "傾向" in emotion_status), None)
    if isinstance(result, dict) and result.get("emotion") in LABEL_TEXT:
        predicted = result["emotion"]
    original = result.get("model_emotion", predicted) if isinstance(result, dict) else predicted
    for key, name in LABEL_TEXT.items():
        score = scores.get(key) if isinstance(scores, dict) else None
        if key == "angry" and score is None and isinstance(scores, dict):
            score = scores.get("negative")
        if isinstance(score, (float, int)) and not isinstance(score, bool) and 0 <= score <= 1:
            marker = " data-primary" if key == original else ""
            rows.append(
                f'<div class="score" data-mood="{key}"{marker}><span>{name}</span>'
                f'<meter min="0" max="1" value="{score}" aria-label="{name}"></meter>'
                f'<span>{score:.2%}</span></div>'
            )
    if rows:
        breakdown = '<h3>原始情緒分布</h3>' + "".join(rows)
    elif record_id:
        breakdown = '<p>這筆紀錄沒有可顯示的情緒分數。</p>'
    else:
        breakdown = '<p>錄音或上傳音檔並送出後，就能查看各種情緒的分數與逐字稿。</p>'
    return breakdown, predicted, bool(stored and stored.get("status", "ok") == "ok")


def _present(callback):
    """Decorate the three readings without coupling the chat service to HTML."""
    @wraps(callback)
    def render(*args):
        history, status, user, mood, confidence, transcript, record_id, chat_id, speaker, choices, *tail = callback(*args)
        breakdown, predicted, can_correct = _analysis_view(record_id, mood)
        return (
            history, status, _metric("目前使用者", user, "user"),
            _metric("聲音情緒", mood, "mood"), _metric("身分信心度", confidence, "id"),
            transcript, record_id, chat_id, speaker, choices,
            breakdown, predicted, transcript if can_correct else "", "", gr.update(interactive=can_correct), *tail,
        )
    return render


def _correct_turn(record_id, speaker, emotion, correction, deferred=None):
    """Do not replace the compact toolbar with the back office's full report."""
    if not _analysis_record(record_id) or emotion not in LABEL_TEXT:
        return "請先選取一段有分析結果的錄音，並選擇正確情緒。", *(gr.skip() for _ in range(4))
    summary, _, _, _ = _save_combined_correction(record_id, speaker, emotion, correction, deferred)
    if not summary.startswith("### 更正已保存"):
        return summary, *(gr.skip() for _ in range(4))
    return (
        summary, _metric("目前使用者", speaker, "user"),
        _metric("聲音情緒", LABEL_TEXT[emotion] + "（已更正）", "mood"),
        _metric("身分信心度", "—", "id"), correction.strip() or gr.skip(),
    )


def _save_turn_and_refresh(record_id, speaker, emotion, correction, chat_id, query, speaker_filter):
    """Publish the saved turn before the optional, slower classifier update."""
    def notice(message, enabled=True):
        return (message, *(gr.skip() for _ in range(8)), gr.update(interactive=enabled))

    record = _analysis_record(record_id)
    chat = _STORE.load_conversation(chat_id or "")
    if (record.get("status") != "ok" or not isinstance(record.get("identity"), dict)
            or not isinstance(record.get("emotion"), dict) or not chat or not chat.voice_turns
            or chat.voice_turns[-1].get("record_id") != record_id):
        yield notice("請重新選取含有錄音的對話，再試一次。")
        return
    turn = chat.voice_turns[-1]
    previous = (record.get("transcript") or {}).get("corrected_text") or turn.get("transcript") or ""
    edited = (correction or "").strip()
    text = to_traditional_chinese(edited) if edited else previous
    new_speaker = speaker if speaker != record["identity"].get("speaker") and speaker in KNOWN_SPEAKERS else None
    new_emotion = emotion if emotion != record["emotion"].get("emotion") else None
    if not speaker or emotion not in LABEL_TEXT:
        yield notice("請選擇說話者與情緒。")
        return
    if speaker == record["identity"].get("speaker") and not new_emotion and text == previous == turn.get("transcript"):
        yield notice("內容沒有變更。請編輯逐字稿或更改選項後再儲存。")
        return
    yield notice("正在儲存更正…", False)
    deferred = []
    try:
        summary = _correct_turn(record_id, speaker, emotion, text if text != previous else "", deferred)[0]
        if not deferred:
            logger.warning("Failed to persist voice correction: %s", summary)
            yield notice("無法儲存更正，請檢查分析紀錄和原始轉寫檔是否完整。")
            return
        _STORE.correct_voice_turn(chat_id, record_id, speaker, emotion, text)
        refreshed = _present(_load_chat)(chat_id, query, speaker_filter)
    except Exception:
        logger.exception("Could not synchronize voice correction")
        yield notice("無法同步對話，請重新選取對話後再試。")
        return
    models = "與".join(n for n, value in (("身分", new_speaker), ("情緒", new_emotion)) if value)
    message = "更正已儲存，對話已同步。" + (f"正在更新{models}模型…" if models else "")
    yield (message, *refreshed[2:6], refreshed[0], refreshed[9], refreshed[10], refreshed[12],
           gr.update(interactive=not models))
    if models:
        try:
            note = _update_corrected_models(deferred[0], new_speaker, new_emotion)
            yield notice("更正已儲存。" + (note or "缺少處理後的錄音，未更新模型。"))
        except Exception:
            logger.exception("Classifier update failed after saving correction")
            yield notice(f"更正已儲存，但{models}模型未完成更新。請到訓練後台檢查錄音。")


def build_showcase_demo() -> gr.Blocks:
    """Build the public-facing local competition chat workspace."""
    with gr.Blocks(title="具身分辨識與情緒感知的聊天機器人") as demo:
        with gr.Row(elem_id="workspace"):
            with gr.Column(elem_id="history-sidebar", min_width=0):
                _fragment("brand", "brand-block")
                new_chat = gr.Button("新增對話", elem_id="new-chat", variant="primary")
                history_search = gr.Textbox(
                    label="搜尋歷史對話", placeholder="搜尋對話", show_label=False,
                    elem_id="history-search", max_lines=1, container=False,
                )
                with gr.Row(elem_id="archive-controls"):
                    gr.HTML('<h2>歷史對話</h2>', apply_default_css=False, min_width=0)
                    speaker_filter = gr.Dropdown(
                        choices=[_ALL_SPEAKERS, *KNOWN_SPEAKERS, UNKNOWN_SPEAKER], value=_ALL_SPEAKERS,
                        label="篩選使用者", show_label=False, filterable=False, container=False,
                        elem_id="speaker-filter", min_width=0,
                    )
                history_picker = gr.Radio(
                    choices=_history_choices(), label="歷史對話", show_label=False, elem_id="history-list",
                    interactive=True, buttons=[],
                )
                delete_chat = gr.Button("刪除選取對話", elem_id="delete-history")
                _fragment("links", "sidebar-links")
            with gr.Column(elem_id="chat-main", min_width=0):
                gr.HTML(
                    _companion_header(), elem_id="companion-header",
                    css_template=COMPANION_HEADER_CSS, apply_default_css=False,
                    js_on_load=COMPANION_HEADER_JS,
                )
                with gr.Row(elem_id="chat-status", elem_classes=["lens"]):
                    user_status = _reading("目前使用者", UNKNOWN_SPEAKER, "user", "current-user")
                    emotion_status = _reading("聲音情緒", "未分析", "mood", "current-emotion")
                    confidence_status = _reading("身分信心度", "—", "id", "identity-confidence")
                with gr.Column(elem_id="chat-content", min_width=0):
                    _fragment("welcome", "welcome")
                    history_view = gr.Chatbot(
                        label="聊天內容", show_label=False, elem_id="showcase-chat",
                        buttons=["copy"], height="100%", min_height=0,
                    )
                status = gr.Markdown("", elem_id="turn-note")
                _fragment("feedback", "voice-feedback")
                with gr.Row(elem_id="input-dock", elem_classes=["lens"]):
                    upload = gr.File(
                        file_types=SUPPORTED_AUDIO_UPLOAD_TYPES, type="filepath", show_label=False,
                        label="上傳音檔", elem_id="upload-input", min_width=0, interactive=True,
                    )
                    message = gr.Textbox(
                        label="輸入訊息", show_label=False, placeholder="輸入訊息…", lines=1,
                        max_lines=4, elem_id="message-box", container=False, min_width=0,
                    )
                    microphone = gr.Audio(
                        sources=["upload"], type="filepath", show_label=False, elem_id="audio-input",
                        min_width=0, interactive=True,
                    )
                    gr.HTML(BROWSER_RECORDER_HTML, elem_id="browser-recorder", apply_default_css=False, min_width=0)
                    send = gr.Button("送出", variant="primary", elem_id="send-message", min_width=0)
                discard = gr.Button("移除音檔", elem_id="discard-file")
                reply_audio = gr.Audio(type="filepath", format="wav", visible=False, interactive=False)
                speech_request = gr.State(None)
                conversation_state = gr.State(None)
                record_state = gr.State("")
            with gr.Column(elem_id="analysis-sheet", min_width=0, elem_classes=["lens"]):
                _fragment("sheet-heading", "sheet-header")
                scores = gr.HTML(_analysis_view("", "")[0], elem_id="scores", apply_default_css=False)
                transcript = gr.Textbox(elem_id="transcript-view", label="本次繁體中文轉寫", interactive=False, lines=2, max_lines=5)
                speaker = gr.Dropdown(choices=[*KNOWN_SPEAKERS, UNKNOWN_SPEAKER], value=UNKNOWN_SPEAKER, label="正確說話者", interactive=True, filterable=False)
                emotion = gr.Dropdown(choices=EMOTION_CHOICES, value=None, elem_id="edit-emotion", label="正確情緒", interactive=True, filterable=False)
                correction = gr.Textbox(elem_id="edit-transcript", label="編輯逐字稿", lines=2, max_lines=5, interactive=True)
                save = gr.Button("儲存更正", variant="primary", elem_id="save-correction", interactive=False)
                correction_status = gr.Markdown("", elem_id="correction-note")
                clear = gr.Button("清除目前內容", elem_id="clear-chat")

        refresh = [
            history_view, status, user_status, emotion_status, confidence_status, transcript,
            record_state, conversation_state, speaker, history_picker, scores, emotion,
            correction, correction_status, save,
        ]
        filters = [history_search, speaker_filter]
        attachments = [microphone, upload]
        gr.on(
            [history_search.change, speaker_filter.input], _history_selection, inputs=[*filters, conversation_state],
            outputs=history_picker, show_progress="hidden", trigger_mode="always_last",
        )
        # Only a manual selection should load another conversation. Refreshing choices
        # on send/search must not trigger a second load or reset the current turn.
        for action, method, handler, inputs in (
            (new_chat, "click", _new_chat, filters),
            (history_picker, "input", _load_chat, [history_picker, *filters]),
            (delete_chat, "click", _delete_chat, [history_picker, *filters]),
            (clear, "click", _new_chat, filters),
        ):
            event = getattr(action, method)
            event(_present(handler), inputs=inputs, outputs=refresh, show_progress="hidden").success(
                lambda: (None, None, ""), outputs=[*attachments, message], queue=False, show_progress="hidden",
            )
            event(fn=None, js=COMPANION_RESET_JS, queue=False)
        discard.click(lambda: (None, None), outputs=attachments, queue=False, show_progress="hidden")
        for source in attachments:
            source.change(fn=None, inputs=source, js=_attachment_js(source.elem_id), queue=False)
        send_event = send.click(
            _present(_run_turn), inputs=[message, *attachments, history_view, conversation_state, *filters],
            outputs=[*refresh, *attachments, speech_request], js=COMPANION_START_JS, show_progress="hidden",
        )
        send_event.success(fn=None, inputs=status, js=TURN_DONE_JS, queue=False)
        playback = send_event.success(
            _play_reply, inputs=speech_request, outputs=[reply_audio, status], show_progress="hidden",
        )
        playback.success(fn=None, inputs=reply_audio, js=COMPANION_SPEECH_JS, queue=False)
        for event in (send_event, playback):
            event.failure(fn=None, js=COMPANION_RESET_JS, queue=False)
        save.click(
            _save_turn_and_refresh, inputs=[record_state, speaker, emotion, correction, conversation_state, *filters],
            outputs=[correction_status, user_status, emotion_status, confidence_status, transcript,
                     history_view, history_picker, scores, correction, save],
            show_progress="hidden", concurrency_id="review-recording",
        )
    return demo
