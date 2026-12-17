"""Front-end behavior at the interface between Gradio and the local voice models."""

import json
from types import SimpleNamespace

import pytest

from speech_emotion import showcase_ui as ui
from speech_emotion.chat_memory import ConversationStore


@pytest.fixture
def demo_store(monkeypatch, tmp_path):
    store = ConversationStore(tmp_path)
    monkeypatch.setattr(ui, "_STORE", store)
    monkeypatch.setattr(ui, "WORKSPACE", SimpleNamespace(root=tmp_path))
    records = tmp_path / "05_完整分析紀錄" / "records"
    records.mkdir(parents=True)
    record = {
        "emotion": {"scores": {"positive": .1606, "calm": .4474, "angry": .3918, "sad": .0001}},
        "identity": {"classifier_scores": {"one": .8945, "two": .1055}},
        "status": "ok",
    }
    (records / "voice1.json").write_text(json.dumps(record), encoding="utf-8")
    return store


def test_selected_record_has_separate_identity_and_emotion_scores(demo_store):
    chat = demo_store.create_conversation("未知使用者")
    demo_store.save_turn(chat.id, chat.speaker, "你好", "你好", "你好", "calm", "voice1")
    result = ui._present(ui._load_chat)(chat.id, "", "全部使用者")
    assert result[6] == "voice1"
    assert "平靜傾向 (44.74%)" in result[3] and "89.45%" not in result[3]
    assert "身分信心度" in result[4] and "89.45%" in result[4]
    assert result[10].count("<meter") == 4
    assert 'data-mood="calm" data-primary' in result[10] and result[10].count("data-primary") == 1
    assert all(pct in result[10] for pct in ("16.06%", "44.74%", "39.18%", "0.01%"))
    assert result[11] == "calm"
    assert result[14]["interactive"] is True
    assert ui._history_selection("你好", "全部使用者", chat.id)["value"] == chat.id
    assert ui._history_selection("找不到", "全部使用者", chat.id)["value"] is None


def test_new_or_missing_voice_has_no_stale_readings(demo_store):
    for record in ("", "../voice1", "absent"):
        detail, emotion, can_save = ui._analysis_view(record, "未分析")
        assert "<meter" not in detail and emotion is None and not can_save
    result = ui._present(ui._new_chat)("", "全部使用者")
    assert result[6] == "" and result[7] is None
    assert result[11] is None and not result[14]["interactive"]
    assert "<script>" not in ui._metric("目前使用者", "目前使用者：<script>", "user")


def test_broken_and_legacy_scores_are_handled(monkeypatch):
    scores = {"negative": .81, "sad": True, "positive": 1.2, "calm": float("nan")}
    monkeypatch.setattr(ui, "_analysis_record", lambda _: {"emotion": {"scores": scores}})
    detail, predicted, _ = ui._analysis_view("voice2", "聲音情緒（模型判斷）：生氣傾向 (81.00%)")
    assert detail.count("<meter") == 1 and "81.00%" in detail and predicted == "angry"


def test_manual_label_does_not_receive_a_model_score(monkeypatch, demo_store):
    monkeypatch.setattr(ui, "_save_combined_correction", lambda *args: ("### 更正已保存", "", "", ""))
    result = ui._correct_turn("voice1", "未知使用者", "sad", "")
    assert "悲傷（已更正）" in result[2]
    assert "%" not in result[2] and "%" not in result[3]


def test_chat_layout_assets_and_events(demo_store):
    config = ui.build_showcase_demo().get_config_file()
    ids = {component["props"].get("elem_id"): component["id"] for component in config["components"]}
    assert all(name in ids for name in ("welcome", "input-dock", "analysis-sheet", "scores", "history-list"))
    assert ui._QUARTZ.is_file() and ui._asset_url(ui._QUARTZ) in ui.SHOWCASE_CSS
    assert "archive-controls" in ids and "voice-orb" in ui._asset("welcome.html")
    send = next(event for event in config["dependencies"] if event["api_name"] == "_run_turn")
    assert send["inputs"][3] == ids["showcase-chat"] and ids["scores"] in send["outputs"]
    assert not any([ids["history-list"], "change"] in event["targets"] for event in config["dependencies"])
    assert "prefers-reduced-motion" in ui.SHOWCASE_CSS
    assert "prefers-reduced-transparency" in ui.SHOWCASE_CSS
    assert "isComposing" in ui.COMPANION_HEADER_JS
    assert "cancel-capture" in ui.BROWSER_RECORDER_DOCUMENT


def test_glass_renderer_is_bundled_and_local():
    assert ui._asset_url(ui._GLASS_MODULE) in ui.COMPANION_HEADER_JS
    assert "@glass_renderer" not in ui.COMPANION_HEADER_JS
    assert "api.GlassRenderer.create" in ui.COMPANION_HEADER_JS
    assert "api.htmlInCanvasSupported()" in ui.COMPANION_HEADER_JS
    assert "api.advanceFluid" in ui.COMPANION_HEADER_JS and "new api.Flex" in ui.COMPANION_HEADER_JS
    assert "prefers-contrast: more" in ui.COMPANION_HEADER_JS
    renderer = ui._GLASS_MODULE.read_text(encoding="utf-8")
    assert "GlassRenderer,htmlInCanvasSupported" in renderer
    assert "robinWongM/liquid-glass" in renderer
    for name in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
        assert ui._GLASS_MODULE.with_name(name).is_file()


def test_local_type_and_voice_light():
    assert ui._FONT_TC.read_bytes().startswith(b"wOF2")
    assert ui._FONT_TC.with_name("OFL.txt").is_file()
    assert ui._asset_url(ui._FONT_TC) in ui.SHOWCASE_CSS
    assert "@font_tc" not in ui.SHOWCASE_CSS
    assert "font-display:swap" in ui.SHOWCASE_CSS
    assert "--power" in ui.BROWSER_RECORDER_DOCUMENT
    assert "data-recording] .voice-light" in ui.SHOWCASE_CSS
    assert "data-busy] .voice-light" in ui.SHOWCASE_CSS
    assert "light.remove()" in ui.COMPANION_HEADER_JS
