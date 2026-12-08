"""Shared training and display labels for the personal emotion model."""

LABEL_TEXT = {
    "positive": "正面",
    "calm": "平靜",
    "angry": "生氣",
    "sad": "悲傷",
}
PERSONAL_LABELS = tuple(LABEL_TEXT)
LEGACY_ANGER_LABEL = "negative"


def canonical_emotion_label(label: str) -> str:
    """Read the old negative class as anger in existing project data."""
    return "angry" if label == LEGACY_ANGER_LABEL else label


def emotion_label_text(label: object, default: str = "未知") -> str:
    return LABEL_TEXT.get(canonical_emotion_label(str(label)), default)


def emotion_tendency_text(label: object) -> str:
    text = emotion_label_text(label, default="")
    return f"{text}傾向" if text else "未分析"
