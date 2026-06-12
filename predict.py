from pathlib import Path

import joblib


# Load the saved model and vectorizer
models_folder = Path("saved_models")

model = joblib.load(models_folder / "model.pkl")
vectorizer = joblib.load(models_folder / "vectorizer.pkl")

print("Saved model loaded successfully.")

# Get a news article from the user
print("\nPaste a news article below.")
article = input("Article: ")

# Convert the article into TF-IDF features
article_tfidf = vectorizer.transform([article])

# Predict the label and calculate its decision score
prediction = model.predict(article_tfidf)[0]
score = model.decision_function(article_tfidf)[0]

# Display the result
print("\nPrediction:", prediction)
print("Decision score:", round(score, 3))
