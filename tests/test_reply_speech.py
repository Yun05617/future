import json
import os
import subprocess
import sys
import wave

import pytest

from speech_emotion import reply_speech


@pytest.mark.skipif(os.name != "nt", reason="Windows speech adapter")
def test_reply_text_is_data_and_repeated_playback_uses_cached_audio(monkeypatch, tmp_path):
    calls = []
    text = '你好。 "quoted" $(literal-text)\n第二行'

    def fake_run(command, **kwargs):
        payload = json.loads(kwargs["input"])
        calls.append(payload)
        assert command[0].endswith("powershell.exe")
        assert text not in " ".join(command)
        with wave.open(payload["output_path"], "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(16000)
            audio.writeframes(b"\x01\x00" * 1600)

    monkeypatch.setattr(reply_speech.subprocess, "run", fake_run)
    output = reply_speech.synthesize_reply(text, "female", tmp_path)
    assert reply_speech.synthesize_reply(text, "female", tmp_path) == output
    assert reply_speech.synthesize_reply(text, "male", tmp_path) != output
    assert [call["voice_gender"] for call in calls] == ["female", "male"]
    assert calls[0]["text"] == text
    assert output.read_bytes()[:4] == b"RIFF"


@pytest.mark.skipif(os.name != "nt", reason="Windows speech adapter")
def test_failed_synthesis_removes_partial_audio(monkeypatch, tmp_path):
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args[0], stderr=b"Speech engine unavailable")

    monkeypatch.setattr(reply_speech.subprocess, "run", fail)
    with pytest.raises(reply_speech.ReplySpeechError):
        reply_speech.synthesize_reply("你好", "male", tmp_path)
    assert not list(tmp_path.glob("*.wav"))


def test_turn_without_new_reply_skips_synthesis_and_preserves_status(monkeypatch):
    from speech_emotion.showcase_ui import _play_reply

    def synthesize(*args):
        pytest.fail("A turn without a reply must not synthesize speech")

    monkeypatch.setattr("speech_emotion.showcase_ui.synthesize_reply", synthesize)
    assert _play_reply(None) == (None, {"__type__": "update"})


@pytest.mark.parametrize(("character", "gender"), [
    ("姜昀廷", "female"),
    ("紀律廷", "female"),
    ("趙科翰", "female"),
    ("莊媗丞", "male"),
    ("未知使用者", "male"),
    ("未設定角色", "male"),
])
def test_reply_playback_uses_the_displayed_characters_voice(monkeypatch, tmp_path, character, gender):
    from speech_emotion import showcase_ui

    captured = {}

    def synthesize(text, voice_gender, directory):
        captured.update(text=text, voice_gender=voice_gender)
        path = tmp_path / "reply.wav"
        with wave.open(str(path), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(b"\x01\x00" * 1600)
        return path

    monkeypatch.setattr(showcase_ui, "synthesize_reply", synthesize)
    audio, error = showcase_ui._play_reply(("你好", character))

    assert captured == {"text": "你好", "voice_gender": gender}
    assert audio.startswith(b"RIFF")
    assert error == ""


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS speech adapter")
def test_macos_reply_uses_local_say_and_converts_to_wav(monkeypatch, tmp_path):
    calls = []
    text = '你好，這是自動語音。$(不應執行)'

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        assert text not in " ".join(command)
        if command[0] == "/usr/bin/say":
            assert kwargs["input"] == text
            output = command[command.index("-o") + 1]
            open(output, "wb").write(b"FORM" + b"\x00" * 64)
        else:
            output = command[-1]
            with wave.open(output, "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(24000)
                audio.writeframes(b"\x01\x00" * 240)

    monkeypatch.setattr(reply_speech.subprocess, "run", fake_run)
    monkeypatch.setattr(reply_speech.shutil, "which", lambda name: f"/usr/bin/{name}")
    output = reply_speech.synthesize_reply(text, "female", tmp_path)

    assert output.read_bytes()[:4] == b"RIFF"
    assert calls[0][0][0] == "/usr/bin/say"
    assert len(calls) == 2
