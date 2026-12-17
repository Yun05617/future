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


def emotion_tendency_text(label: object, scores: object = None) -> str:
    canonical_label = canonical_emotion_label(str(label))
    text = LABEL_TEXT.get(canonical_label)
    if text is None:
        return "未分析"
    tendency = f"{text}傾向"
    if not isinstance(scores, dict):
        return tendency
    score = scores.get(canonical_label)
    if score is None and canonical_label == "angry":
        score = scores.get(LEGACY_ANGER_LABEL)
    if isinstance(score, (int, float)) and not isinstance(score, bool) and 0 <= score <= 1:
        return f"{tendency} ({score:.2%})"
    return tendency
