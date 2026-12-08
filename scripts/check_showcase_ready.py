"""Confirm the running showcase has animated characters and automatic speech."""

import json
from urllib.request import urlopen


def verify_showcase_config(config: dict) -> None:
    headers = [
        item for item in config.get("components", [])
        if item.get("props", {}).get("elem_id") == "companion-header"
    ]
    voice_turns = [
        item for item in config.get("dependencies", [])
        if item.get("api_name") == "_run_turn"
    ]
    if not headers or "companion-turn-start" not in headers[0]["props"].get("js_on_load", ""):
        raise ValueError("An older showcase is still running: updated portrait is missing.")
    header = headers[0]["props"]
    if not all(marker in header.get("value", "") for marker in (
        'id="character-config"', 'class="character-base"',
        'class="character-talk"', 'class="character-blink"',
    )) or "companion-speech-ready" not in header.get("js_on_load", ""):
        raise ValueError("An older showcase is still running: animated characters are missing.")
    if not voice_turns or "companion-turn-start" not in (voice_turns[0].get("js") or ""):
        raise ValueError("An older showcase is still running: portrait fade hook is missing.")
    if not any(event.get("api_name") == "_play_reply" and event.get("trigger_after") is not None
               for event in config.get("dependencies", [])):
        raise ValueError("Automatic reply speech is not connected to the chat turn.")
    if '<audio id="reply-audio" hidden' not in header.get("value", ""):
        raise ValueError("An older showcase is still running: the reply player should be hidden.")


def verify_augmentation_config(config: dict) -> None:
    if not any(event.get('api_name') == 'export_audio_experiments'
               for event in config.get('dependencies', [])):
        raise ValueError('The audio augmentation tool is not running on port 7876.')


if __name__ == "__main__":
    with urlopen("http://127.0.0.1:7862/config", timeout=5) as response:
        verify_showcase_config(json.load(response))
    with urlopen("http://127.0.0.1:7876/config", timeout=5) as response:
        verify_augmentation_config(json.load(response))
    print("Verified: showcase and audio augmentation are loaded.")
