import importlib.util
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location("check_showcase_ready", Path("scripts/check_showcase_ready.py"))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_startup_rejects_old_showcase():
    with pytest.raises(ValueError, match="older showcase"):
        module.verify_showcase_config({"components": [], "dependencies": []})


def test_startup_accepts_updated_showcase():
    from speech_emotion.showcase_ui import build_showcase_demo

    module.verify_showcase_config(build_showcase_demo().get_config_file())


def test_startup_rejects_static_portrait_with_old_voice_hooks():
    from speech_emotion.showcase_ui import build_showcase_demo

    config = build_showcase_demo().get_config_file()
    header = next(item for item in config["components"]
                  if item["props"].get("elem_id") == "companion-header")
    header["props"]["value"] = '<img src="old-portrait.png">'
    with pytest.raises(ValueError, match="animated characters"):
        module.verify_showcase_config(config)


def test_startup_rejects_missing_automatic_speech_chain():
    from speech_emotion.showcase_ui import build_showcase_demo

    config = build_showcase_demo().get_config_file()
    config["dependencies"] = [event for event in config["dependencies"]
                              if event.get("api_name") != "_play_reply"]
    with pytest.raises(ValueError, match="Automatic reply speech"):
        module.verify_showcase_config(config)
