from pathlib import Path
from sklearn.model_selection import train_test_split
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, confusion_matrix , classification_report
import joblib


# Load the dataset
data_path = Path("data") / "news.csv"
print("Dataset location:", data_path)
print("Does the file exist?", data_path.exists())

df = pd.read_csv(data_path)
print("\nDataset loaded successfully.")
print("Dataset shape:", df.shape)

# Inspect and clean the dataset
print("\nColumn names:")
print(df.columns)
print("\nFirst 5 rows of the dataset:")
print(df.head())

print("\nMissing values in each column:")
print(df.isnull().sum())
df = df.dropna(subset=["text", "label"])

print("\nDataset shape after dropping missing values:", df.shape)

# Separate the article text from the labels
articles = df["text"]
labels = df["label"]

print("\nNumber of usable articles:", len(df))
print("\nNumber of articles for each label:")
print(labels.value_counts())

# Split the data into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(
    articles,
    labels,
    test_size=0.2,
    random_state=67,
    stratify=labels,
)

print("\nTraining articles:", len(x_train))
print("Testing articles:", len(x_test))

print("\nTraining label counts:")
print(y_train.value_counts())

print("\nTesting label counts:")
print(y_test.value_counts())

# Convert the article text into TF-IDF features
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_df=0.75,
)

x_train_tfidf = vectorizer.fit_transform(x_train)
x_test_tfidf = vectorizer.transform(x_test)

print("\nTF-IDF conversion complete.")
print("Training matrix shape:", x_train_tfidf.shape)
print("Testing matrix shape:", x_test_tfidf.shape)
print("Number of learned words:", len(vectorizer.get_feature_names_out()))

# Create and train the classifier
model = SGDClassifier(
    loss="hinge",
    penalty=None,
    learning_rate="pa1",
    eta0=1.0,
    max_iter=2000,
    random_state=67,
)

model.fit(x_train_tfidf, y_train)

print("\nModel training complete.")

# Generate predictions
predictions = model.predict(x_test_tfidf)

print("\nFirst 10 predicted labels:")
print(predictions[:10])

print("\nFirst 10 correct labels:")
print(y_test.iloc[:10].to_numpy())

# Calculate model accuracy
accuracy = accuracy_score(y_test, predictions)

print(f"\nAccuracy: {accuracy * 100:.2f}%")

# Build the confusion matrix
matrix = confusion_matrix(
    y_test,
    predictions,
    labels=["FAKE", "REAL"],
)

print("\nConfusion matrix:")
print("Rows = correct labels")
print("Columns = model predictions")
print("Label order = [FAKE, REAL]")
print(matrix)

# Count incorrect predictions
wrong_predictions = (y_test != predictions).sum()

print("\nNumber of incorrect predictions:", wrong_predictions)
print("Total testing articles:", len(y_test))

# Save the trained model and vectorizer
models_folder = Path("saved_models")
models_folder.mkdir(exist_ok=True)
joblib.dump(model, models_folder / "model.pkl")
joblib.dump(vectorizer, models_folder / "vectorizer.pkl")

wrong_predictions = (y_test != predictions).sum()

print("\nNumber of incorrect predictions:", wrong_predictions)
print("Total testing articles:", len(y_test))

print("\nClassification report:")
print(
    classification_report(
        y_test,
        predictions,
        labels=["FAKE", "REAL"],
        target_names=["FAKE", "REAL"],
    )
)