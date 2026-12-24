import streamlit as st
from model.predict import predict_email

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
        st.caption(f"الموديل: {res['model']}")
