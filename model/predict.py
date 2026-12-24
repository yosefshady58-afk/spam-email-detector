import re


def predict_email(text: str):
    cleaned = (text or "").strip().lower()
    spam_hits = sum(
        1
        for token in ("free", "win", "winner", "click", "prize", "urgent", "http", "https", "claim")
        if re.search(rf"\b{re.escape(token)}\b", cleaned)
    )
    is_spam = spam_hits >= 2
    label = "Spam" if is_spam else "Ham"
    confidence = min(0.95, 0.55 + spam_hits * 0.1) if is_spam else 0.75
    return label, confidence
