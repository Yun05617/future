"""Keep quiet speech available to the recognizer without changing speaker features."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from speech_emotion.integrated_demo import AnalysisServices
from speech_emotion.showcase_chat import run_showcase_chat_turn
from speech_emotion.speaker_identity import IdentityResult
from speech_emotion.traditional_chinese import to_traditional_chinese
from speech_emotion.transcription import (
    OpenAIWhisperTranscriber, TranscriptError, _prepare_speech, _speech_text,
)
from speech_emotion.workspace import ProjectWorkspace


def segment(text="你好", silence=0.2, score=-0.55, ratio=1.0):
    return dict(text=text, no_speech_prob=silence, avg_logprob=score, compression_ratio=ratio)


def test_quiet_speech_gets_bounded_gain_and_no_sampling(monkeypatch):
    samples = np.array([0.01, -0.05], dtype=np.float32)
    decoder = Mock()
    decoder.transcribe.return_value = {"segments": [segment()]}
    whisper = SimpleNamespace(load_audio=Mock(return_value=samples))
    monkeypatch.setitem(sys.modules, "whisper", whisper)
    asr = OpenAIWhisperTranscriber()
    asr._model = decoder
    assert asr.transcribe(Path("input.audio")) == "你好"
    args, opts = decoder.transcribe.call_args
    np.testing.assert_allclose(args[0], [0.13, -0.65])
    np.testing.assert_allclose(samples, [0.01, -0.05])
    assert opts["temperature"] == 0 and opts["beam_size"] == 3
    assert opts["language"] == "zh" and not opts["condition_on_previous_text"]
    np.testing.assert_allclose(_prepare_speech(np.array([0.002])), [0.032])
    np.testing.assert_allclose(_prepare_speech(np.array([-0.98])), [-0.98])


@pytest.mark.parametrize("samples", [[], [0.0], [float("nan")], [1e-6]])
def test_no_gain_on_unusable_signal(samples):
    with pytest.raises(TranscriptError):
        _prepare_speech(np.array(samples))


@pytest.mark.parametrize("segments", [
    [], [segment(silence=0.9)], [segment(score=-1.79)], [segment(ratio=3)],
])
def test_unreliable_windows_do_not_become_messages(segments):
    with pytest.raises(TranscriptError, match="沒有聽清楚"):
        _speech_text({"segments": segments})


def test_keep_reliable_speech_and_preserve_english():
    windows = [segment("Hello "), segment("字幕", silence=0.94), segment("聽得到嗎")]
    assert _speech_text({"segments": windows}) == "Hello 聽得到嗎"
    assert to_traditional_chinese("你現在是什么情緒？么妹") == "你現在是什麼情緒？么妹"


def test_bad_transcript_keeps_independent_results_without_chatting(tmp_path, wav_factory):
    workspace = ProjectWorkspace(tmp_path / "demo")
    source = wav_factory("line.wav", 0.03 * np.sin(np.arange(32000) * 0.08))
    identity = Mock()
    identity.identify.return_value = IdentityResult("姜昀廷", {"姜昀廷": 0.88}, False, 1.0)
    emotion = Mock()
    emotion.predict.return_value = {"emotion": "calm", "scores": {"calm": 1.0}}
    asr, client = Mock(), Mock()
    asr.transcribe.side_effect = TranscriptError("請重新錄音")
    result = run_showcase_chat_turn(
        "", str(source), None, [], workspace, AnalysisServices(identity, emotion, asr), client,
    )
    assert result.error == "請重新錄音"
    assert result.history == [] and "姜昀廷" in result.user_status and "平靜" in result.emotion_status
    assert result.analysis.archive_path.read_bytes() == source.read_bytes()
    identity.identify.assert_called_once_with(result.analysis.processed_path)
    emotion.predict.assert_called_once_with(result.analysis.archive_path)
    asr.transcribe.assert_called_once_with(result.analysis.archive_path)
    client.chat.assert_not_called()
