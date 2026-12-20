"""Fetch the pinned research encoder once. No user audio is sent."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REVISION = "6eba34a2485ea31cb03600241787c3a5edab8626"
URL = ("https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
       f"/resolve/{REVISION}/model.safetensors")
SHA = "efa5ac1a13b2d2f42182738e44794b1eb4c0cdd221a8b4ae11304c3a5f5fae95"
SIZE = 661375508


def valid(path):
    if not path.is_file() or path.stat().st_size != SIZE:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == SHA


def download(target):
    import httpx
    print("Downloading audEERING V3 encoder (661 MB, research use only)...", flush=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        with httpx.stream("GET", URL, follow_redirects=True, timeout=90) as res:
            res.raise_for_status()
            with temp.open("wb") as f:
                for chunk in res.iter_bytes(1024 * 1024):
                    if f.tell() + len(chunk) > SIZE:
                        raise ValueError("Unexpected encoder size")
                    f.write(chunk)
                    if f.tell() % (64 * 1024 * 1024) == 0:
                        print(f"{f.tell() / SIZE:.0%}", flush=True)
        if not valid(temp):
            raise ValueError("Encoder checksum mismatch")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def prepare():
    folder = ROOT / "offline-models" / "emotion-v3"
    if os.getenv("EMOTION_USE_V2") == "1" or (folder / "disabled").exists():
        print("Emotion V2 selected.")
        return
    head = folder / "four_v3.npz"
    parent = ROOT / "models" / "personal_demo.joblib"
    weights = folder / "aud" / "model.safetensors"
    if not (head.is_file() and (folder / "aud" / "config.json").is_file()):
        raise FileNotFoundError("Incomplete V3 files. Extract the full project ZIP.")
    import numpy as np
    with np.load(head, allow_pickle=False) as data, parent.open("rb") as f:
        if str(data["parent"]) != hashlib.file_digest(f, "sha256").hexdigest():
            print("Personal model changed. Using V2 until V3 is rebuilt.")
            return
    if not valid(weights):
        download(weights)
    print("Emotion V3 encoder verified.")


if __name__ == "__main__":
    try:
        prepare()
    except Exception as error:
        print("V3 setup failed:", type(error).__name__, file=sys.stderr)
        print("Check network, free space and ZIP contents. Retry or create an empty "
              "offline-models/emotion-v3/disabled file to use V2.", file=sys.stderr)
        sys.exit(1)
