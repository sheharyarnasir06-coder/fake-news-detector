from pathlib import Path

import joblib
import streamlit as st


models_folder = Path("saved_models")

model = joblib.load(models_folder / "model.pkl")
vectorizer = joblib.load(models_folder / "vectorizer.pkl")

st.title("Fake News Detector")

st.write(
    "Paste a news article below. "
    "The machine-learning model will classify its writing pattern "
    "as REAL-like or FAKE-like."
)

article = st.text_area(
    "Paste the article text:",
    height=250,
    placeholder="Enter a complete news article here...",
)

check_button = st.button("Check Article")

if check_button:
    if article.strip() == "":
        st.warning("Please paste an article before clicking the button.")
    else:
        article_tfidf = vectorizer.transform([article])

        prediction = model.predict(article_tfidf)[0]
        score = model.decision_function(article_tfidf)[0]

        if prediction == "REAL":
            st.success("Prediction: REAL-like article")
        else:
            st.error("Prediction: FAKE-like article")

        st.write("Decision score:", round(float(score), 3))

        if abs(score) < 0.5:
            st.info("The score is close to zero, so the model's decision is relatively weak.")
        else:
            st.info("A larger absolute score means the model leaned more strongly toward its prediction.")

st.divider()

st.caption(
    "Disclaimer: This project is a text-classification demo. "
    "It identifies writing patterns learned from a historical dataset. "
    "It does not verify claims, search the internet, or replace professional fact-checking."
)