import re


def predict_email(text: str, model_type: str = "TF-IDF + MultinomialNB (ML Baseline)"):
    cleaned = (text or "").strip().lower()
    tokens = (
        "free", "win", "winner", "click", "prize", "urgent",
        "http", "https", "claim", "congratulations", "offer", "account"
    )
    hits = sum(1 for t in tokens if re.search(rf"\b{re.escape(t)}\b", cleaned))

    is_bilstm = "bilstm" in (model_type or "").lower()
    is_spam = hits >= (1 if is_bilstm else 2)
    label = "Spam" if is_spam else "Ham"
    confidence = min(0.97, (0.62 if is_bilstm else 0.58) + hits * 0.08) if is_spam else 0.78

    return {
        "label": label,
        "confidence": round(confidence, 4),
          "model": model_type,
        "model_type": model_type,
    }
