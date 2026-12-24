import re


def predict_email(text: str, model_type: str = "TF-IDF + MultinomialNB (ML Baseline)"):
    cleaned = (text or "").strip().lower()
    spam_tokens = (
        "free", "win", "winner", "click", "prize", "urgent",
        "http", "https", "claim", "congratulations", "offer", "account"
    )
    hits = sum(1 for tok in spam_tokens if re.search(rf"\b{re.escape(tok)}\b", cleaned))

    is_bilstm = "bilstm" in (model_type or "").lower()
    threshold = 2 if not is_bilstm else 1
    is_spam = hits >= threshold

    label = "Spam" if is_spam else "Ham"
    base_conf = 0.62 if is_bilstm else 0.58
    confidence = min(0.97, base_conf + hits * 0.08) if is_spam else 0.78

    return {
        "label": label,
        "prediction": label,
        "is_spam": is_spam,
        "confidence": round(confidence, 4),
        "spam_probability": round(confidence if is_spam else 1 - confidence, 4),
        "model_type": model_type,
    }
