"""Verify the GitHub source ZIP before installing third-party packages."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "release-files.json"
BINARY = {".exe", ".npz", ".joblib", ".png", ".webp", ".woff2"}


def fingerprint(path):
    if path.suffix.lower() in BINARY:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify(root):
    hashes = json.loads((root / MANIFEST).read_text(encoding="utf-8"))["sha256"]
    if not hashes or not {"offline-models/emotion-v3/four_v3.npz", "offline-models/emotion-v3/aud/config.json",
                          "scripts/prepare_emotion_v3.py", "models/personal_demo.joblib", "workspace/03_語音身分辨識/learned_identity.npz",
                          "tools/ffmpeg.exe", "scripts/run_competition_demo.py"} <= hashes.keys():
        raise ValueError("Incomplete manifest")
    errors = []
    for name, expected in hashes.items():
        path = root / name
        if not path.resolve().is_relative_to(root) or not path.is_file():
            errors.append("缺少檔案  " + name)
        elif fingerprint(path) != expected:
            errors.append("內容不同  " + name)
    return len(hashes), errors


def main():
    try:
        count, errors = verify(ROOT)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print("無法讀取檢查清單或專案檔案。請完整解壓縮後再試。", exc)
        return 1
    if errors:
        print("\n".join(errors))
        print(f"共 {len(errors)} 項與發行版不同。請在新資料夾重新解壓縮，保留舊資料。")
        print("若已修改程式或重新訓練模型，內容也會與發行版不同。")
        return 1
    print(f"檢查通過，{count} 個檔案均符合發行版，包含身分與情緒分類器。")
    print("此檢查只比對下載檔案。首次使用仍需安裝相依套件、語音權重及 Ollama 模型。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
