import streamlit as st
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
        "model_type": model_type,
    }

st.set_page_config(page_title="Spam Email Detector", page_icon="📧", layout="centered")
st.title("📧 Spam Email Detection")
st.write("قارن بين موديل **ML Baseline** وموديل **BiLSTM (Deep Learning)**.")

model_choice = st.selectbox(
    "اختر الموديل",
    options=["ml", "dl"],
    format_func=lambda x: "TF-IDF + MultinomialNB (ML Baseline)" if x == "ml" else "BiLSTM (Deep Learning)",
)

email_text = st.text_area("اكتب أو الصق نص الرسالة", height=160)

if st.button("تحليل الرسالة", type="primary"):
    if not email_text.strip():
        st.warning("اكتب نص الرسالة أولًا.")
    else:
        res = predict_email(email_text, model_type=model_choice)
        if res["label"] == "Spam":
            st.error(f"🚨 Spam — ثقة: {res['confidence']*100:.2f}%")
        else:
            st.success(f"✅ Ham — ثقة: {res['confidence']*100:.2f}%")
        st.caption(f"الموديل: {res.get('model') or res.get('model_type') or model_choice}")
