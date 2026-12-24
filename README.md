# Spam Email Detection

End-to-end machine learning and deep learning project for detecting spam emails, comparing a classical ML pipeline with a BiLSTM model and serving predictions via Streamlit.

## Repository Structure

- `app.py` — Streamlit web application for classifying email text.
- `requirements.txt` — Python dependencies required to run the project.
- `notebooks/` — Google Colab training and evaluation notebooks (`spam_detection.ipynb`).
- `.gitignore` — Ignored local and temporary files.

## Setup and Run

```bash
pip install -r requirements.txt
streamlit run app.py
