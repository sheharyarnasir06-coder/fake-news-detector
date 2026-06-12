# Fake News Detector

A beginner-friendly machine-learning project that classifies the writing pattern of a news article as **REAL-like** or **FAKE-like**.

The application uses Natural Language Processing (NLP), TF-IDF text vectorization, and a linear machine-learning classifier. It includes a Streamlit web interface where users can paste an article and receive a prediction.

## Important Disclaimer

This project is a text-classification demonstration. It does not verify facts, search the internet, inspect sources, or replace professional fact-checking.

The model identifies patterns learned from a historical dataset. A prediction of `REAL-like` or `FAKE-like` does not prove whether an article is actually true or false.

## Features

* Loads and cleans a labeled news dataset
* Splits the dataset into training and testing data
* Converts article text into numerical features using TF-IDF
* Trains an SGD-based Passive-Aggressive classifier
* Measures model accuracy
* Displays a confusion matrix
* Saves the trained model and TF-IDF vectorizer
* Predicts labels for custom articles in the terminal
* Provides a simple Streamlit web interface
* Displays a decision score for each prediction

## Model Performance

The model achieved:

```text
Accuracy: 93.21%
```

Confusion matrix:

```text
[[600  33]
 [ 53 581]]
```

Interpretation:

| Actual label | Predicted FAKE | Predicted REAL |
| ------------ | -------------: | -------------: |
| FAKE         |            600 |             33 |
| REAL         |             53 |            581 |

The model correctly classified `1181` out of `1267` testing articles.

### Classification Metrics

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| FAKE | 0.92 | 0.95 | 0.93 | 633 |
| REAL | 0.95 | 0.92 | 0.93 | 634 |

The model performs well on both classes. It detected most fake articles while keeping false accusations relatively low.

## How the Project Works

```text
News dataset
      ↓
Clean the data
      ↓
Split articles into training and testing sets
      ↓
Convert text into TF-IDF numbers
      ↓
Train the classifier
      ↓
Evaluate predictions
      ↓
Save the model and vectorizer
      ↓
Load them inside the Streamlit app
      ↓
Classify user-submitted articles
```

## Project Structure

```text
fake_news_detector/
├── data/
│   └── news.csv
├── saved_models/
│   ├── model.pkl
│   └── vectorizer.pkl
├── app.py
├── predict.py
├── requirements.txt
├── train_model.py
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_LINK_HERE
cd fake_news_detector
```

### 2. Create a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate.bat
```

### 3. Install the required packages

```bash
python -m pip install -r requirements.txt
```

### 4. Add the dataset

Create a folder named:

```text
data
```

Place the CSV file inside it and rename the file:

```text
news.csv
```

The final location should be:

```text
data/news.csv
```

## Train the Model

Run:

```bash
python train_model.py
```

This trains the classifier, prints the evaluation results, and saves the trained files inside:

```text
saved_models/
```

## Test an Article in the Terminal

Run:

```bash
python predict.py
```

Paste an article and press Enter.

The program will display:

```text
Prediction: REAL
Decision score: 1.234
```

or:

```text
Prediction: FAKE
Decision score: -1.234
```

A score farther from zero means the classifier leaned more strongly toward its prediction. The decision score is not a verified probability.

## Run the Web App

Run:

```bash
python -m streamlit run app.py
```

Paste an article into the text area and click:

```text
Check Article
```

## Technologies Used

* Python
* pandas
* scikit-learn
* Streamlit
* joblib
* TF-IDF text vectorization
* SGDClassifier

## What I Learned

Through this project, I learned how to:

* inspect and clean a dataset
* separate input features from labels
* split data into training and testing sets
* avoid data leakage
* convert text into numerical features using TF-IDF
* train and evaluate a text-classification model
* analyze errors using a confusion matrix
* save and reload trained ML components
* create a basic Streamlit interface
* clearly explain the limitations of an ML model

## Future Improvements

Possible improvements include:

* comparing multiple classification algorithms
* adding precision, recall, and F1-score metrics
* testing the model on additional datasets
* improving text preprocessing
* adding support for batch predictions
* deploying the Streamlit app online
* improving the interface design

## Author

Sheharyar Nasir
