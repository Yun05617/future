from types import SimpleNamespace

from speech_emotion import personal_demo_ui as ui


def test_correction_on_fresh_copy_preserves_bundled_models(tmp_path, monkeypatch):
    model = tmp_path / "demo.joblib"
    model.write_bytes(b"existing")
    monkeypatch.setattr(ui, "WORKSPACE", SimpleNamespace(root=tmp_path))
    monkeypatch.setattr(ui, "MODEL_PATH", model)
    monkeypatch.setattr(ui, "RECORDINGS_ROOT", tmp_path / "empty")
    monkeypatch.setattr(ui, "enroll_speaker", lambda *args: None)
    monkeypatch.setattr(ui, "speaker_training_summary", lambda root: {"trained_classes": list(ui.KNOWN_SPEAKERS)})

    def unexpected(*args):
        raise AssertionError("A fresh installation must keep both classifiers")

    monkeypatch.setattr(ui, "rebuild_speaker_profiles", unexpected)
    monkeypatch.setattr(ui, "correct_analysis_and_retrain", unexpected)
    note = ui._update_corrected_models(SimpleNamespace(processed_path=tmp_path / "input.wav"),
                                       next(iter(ui.KNOWN_SPEAKERS)), "sad")
    assert "保留現有聲紋模型" in note and "保留現有情緒模型" in note
