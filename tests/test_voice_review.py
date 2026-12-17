"""Exercise the public chat save flow on isolated records, without training."""
import json

import pytest

from speech_emotion import personal_demo_ui as training, showcase_ui as ui
from speech_emotion.chat_memory import ConversationStore
from speech_emotion.workspace import ProjectWorkspace


@pytest.fixture
def turn(tmp_path, monkeypatch):
    workspace = ProjectWorkspace(tmp_path)
    monkeypatch.setattr(ui, "WORKSPACE", workspace)
    monkeypatch.setattr(training, "WORKSPACE", workspace)
    store = ConversationStore(tmp_path)
    monkeypatch.setattr(ui, "_STORE", store)
    chat = store.create_conversation(ui.UNKNOWN_SPEAKER)
    store.save_turn(chat.id, chat.speaker, "今天有點類", "辛苦了", "今天有點類", "calm", "demo")
    data = dict(record_id="demo", status="ok", archive_path="demo.wav", processed_path="demo.wav",
                total_latency_ms=1, emotion=dict(emotion="calm", scores=dict(calm=.6, positive=.1, angry=.1, sad=.2)),
                identity=dict(speaker=chat.speaker, latency_ms=1, scores={}, classifier_scores=dict(one=.78, two=.22)),
                transcript=dict(record_id="demo", original_text="今天有點類", latency_ms=1))
    for sub, payload in [("05_完整分析紀錄/records", data), ("04_中文語音轉文字/原始轉寫結果", data["transcript"])]:
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
        (tmp_path / sub / "demo.json").write_text(json.dumps(payload), encoding="utf8")
    updates = []

    def train(result, speaker, emotion):
        updates.append((speaker, emotion))
        return "更新完成"

    monkeypatch.setattr(ui, "_update_corrected_models", train)
    return chat, updates


def test_review_saves_text_without_retraining(turn):
    chat, updates = turn
    args = ("demo", chat.speaker, "calm", "今天有點累", chat.id, "", "全部使用者")
    final = list(ui._save_turn_and_refresh(*args))[-1]
    assert "已同步" in final[0] and "60.00%" in final[2] and "78.00%" in final[3]
    assert final[4] == final[5][0]["content"] == final[8] == "今天有點累"
    assert final[5][1]["content"] == "辛苦了"
    saved = ui._STORE.load_conversation(chat.id)
    assert saved.title == saved.summary == saved.voice_turns[0]["transcript"] == "今天有點累"
    assert ui._analysis_record("demo")["transcript"]["original_text"] == "今天有點類"
    assert "沒有變更" in list(ui._save_turn_and_refresh(*args))[-1][0]
    assert not updates


def test_label_update_does_not_discard_edits_or_reassign_scores(turn):
    chat, updates = turn
    list(ui._save_turn_and_refresh("demo", chat.speaker, "calm", "今天有點累", chat.id, "", "全部使用者"))
    flow = ui._save_turn_and_refresh("demo", chat.speaker, "sad", "", chat.id, "", "全部使用者")
    next(flow)
    saved = next(flow)
    assert not updates and "正在更新情緒模型" in saved[0]
    assert "悲傷（已更正）" in saved[2] and "%" not in saved[2]
    assert saved[4] == "今天有點累" and saved[7].count("<meter") == 4
    assert 'data-mood="calm" data-primary' in saved[7]
    list(flow)
    assert updates == [(None, "sad")]
    speaker = next(iter(ui.KNOWN_SPEAKERS))
    list(ui._save_turn_and_refresh("demo", speaker, "sad", "", chat.id, "", "全部使用者"))
    assert updates[-1] == (speaker, None)
    reloaded = ui._present(ui._load_chat)(chat.id, "", "全部使用者")
    assert reloaded[11] == "sad" and reloaded[12] == "今天有點累" and "%" not in reloaded[4]


def test_legacy_correction_and_stale_selection(turn):
    chat, updates = turn
    path = ui.WORKSPACE.root / "05_完整分析紀錄/records/demo.json"
    data = ui._analysis_record("demo")
    data["transcript"]["corrected_text"] = "先前更正"
    path.write_text(json.dumps(data), encoding="utf8")
    loaded = ui._load_chat(chat.id, "", "全部使用者")
    assert loaded[0][0]["content"] == loaded[5] == "先前更正"
    flow = ui._save_turn_and_refresh("demo", chat.speaker, "sad", "別的對話", "missing", "", "全部使用者")
    assert "重新選取" in next(flow)[0]
    assert not updates and ui._analysis_record("demo") == data
    ui._STORE.save_turn(chat.id, chat.speaker, "請解釋", "好", "另外的語音", "calm", "second")
    ui._STORE.correct_voice_turn(chat.id, "second", chat.speaker, "sad", "校正語音")
    assert ui._STORE.load_conversation(chat.id).messages[-2]["content"] == "請解釋"
