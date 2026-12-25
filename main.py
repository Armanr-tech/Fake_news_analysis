"""
Fake News Detection with the ISOT Fake News Dataset
===================================================

Expected files:
    data/Fake.csv
    data/True.csv

Install:
    pip install pandas numpy matplotlib seaborn scikit-learn joblib

Run:
    python fake_news_detection_isot.py

Labels used in this script:
    FAKE = 0
    REAL = 1

This is a text-classification experiment, not a fact-checking system.
"""

from pathlib import Path
import re
import warnings

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------
DATA_DIR = Path("data")
FAKE_FILE = DATA_DIR / "Fake.csv"
REAL_FILE = DATA_DIR / "True.csv"
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20

# ---------------------------------------------------------------------
# 2. Load and label the dataset
# ---------------------------------------------------------------------
def load_dataset():
    if not FAKE_FILE.exists() or not REAL_FILE.exists():
        raise FileNotFoundError(
            "Dataset files not found. Put Fake.csv and True.csv in a "
            "'data' folder beside this script."
        )

    fake = pd.read_csv(FAKE_FILE)
    real = pd.read_csv(REAL_FILE)

    fake["label"] = 0
    real["label"] = 1

    data = pd.concat([fake, real], ignore_index=True)
    print("\nDataset loaded successfully.")
    print("Shape:", data.shape)
    print("\nClass counts:")
    print(data["label"].map({0: "FAKE", 1: "REAL"}).value_counts())

    return data


# ---------------------------------------------------------------------
# 3. Inspect and prepare text
# ---------------------------------------------------------------------
def clean_text(text):
    """Light cleaning; preserve words and punctuation where possible."""
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def prepare_data(data):
    # The ISOT files usually contain title and text columns.
    for col in ["title", "text"]:
        if col not in data.columns:
            data[col] = ""

    data["title"] = data["title"].fillna("").astype(str)
    data["text"] = data["text"].fillna("").astype(str)

    # Combine title and body. Do not use subject/date as model features.
    data["content"] = (
        data["title"].str.strip() + " " + data["text"].str.strip()
    ).str.strip()

    data["content"] = data["content"].map(clean_text)
    data = data[data["content"].str.len() > 0].copy()

    # Remove exact duplicate content before splitting to reduce leakage.
    before = len(data)
    data = data.drop_duplicates(subset=["content"]).reset_index(drop=True)
    print(f"\nRemoved {before - len(data):,} exact duplicate articles.")
    print("Usable articles:", len(data))

    return data[["content", "label"]]


# ---------------------------------------------------------------------
# 4. Train/test split
# ---------------------------------------------------------------------
def split_data(data):
    X_train, X_test, y_train, y_test = train_test_split(
        data["content"],
        data["label"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=data["label"],
    )

    print("\nTraining articles:", len(X_train))
    print("Testing articles:", len(X_test))
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------
# 5. Define models
# ---------------------------------------------------------------------
def build_models():
    # Vectorization is inside each Pipeline so vocabulary and IDF weights
    # are learned from training data only.
    models = {
        "Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(
                stop_words="english",
                max_features=50000,
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95,
                sublinear_tf=True,
            )),
            ("classifier", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            )),
        ]),
        "Linear SVM": Pipeline([
            ("tfidf", TfidfVectorizer(
                stop_words="english",
                max_features=50000,
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95,
                sublinear_tf=True,
            )),
            ("classifier", LinearSVC(class_weight="balanced")),
        ]),
        "Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(
                stop_words="english",
                max_features=50000,
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95,
                sublinear_tf=True,
            )),
            ("classifier", MultinomialNB()),
        ]),
    }
    return models


# ---------------------------------------------------------------------
# 6. Train and evaluate
# ---------------------------------------------------------------------
def train_and_evaluate(models, X_train, X_test, y_train, y_test):
    results = []
    fitted_models = {}

    for name, model in models.items():
        print(f"\n{'=' * 60}\nTraining: {name}")
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions, zero_division=0)
        recall = recall_score(y_test, predictions, zero_division=0)
        f1 = f1_score(y_test, predictions, zero_division=0)

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1,
        })
        fitted_models[name] = model

        print(classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["FAKE", "REAL"],
            zero_division=0,
        ))

        # Save one confusion-matrix figure per model.
        cm = confusion_matrix(y_test, predictions, labels=[0, 1])
        plt.figure(figsize=(5, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["FAKE", "REAL"],
            yticklabels=["FAKE", "REAL"],
        )
        plt.xlabel("Predicted label")
        plt.ylabel("Actual label")
        plt.title(f"Confusion Matrix - {name}")
        plt.tight_layout()
        safe_name = name.lower().replace(" ", "_")
        plt.savefig(OUTPUT_DIR / f"confusion_matrix_{safe_name}.png", dpi=160)
        plt.close()

    results_df = pd.DataFrame(results).sort_values(
        "F1-score", ascending=False
    )
    print("\nModel comparison:")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    # Comparison chart
    plot_df = results_df.set_index("Model")[
        ["Accuracy", "Precision", "Recall", "F1-score"]
    ]
    ax = plot_df.plot(kind="bar", figsize=(10, 5), ylim=(0, 1))
    ax.set_ylabel("Score")
    ax.set_title("ISOT Fake News Detection - Model Comparison")
    ax.tick_params(axis="x", rotation=15)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "model_comparison.png", dpi=160)
    plt.close()

    best_name = results_df.iloc[0]["Model"]
    best_model = fitted_models[best_name]
    joblib.dump(best_model, OUTPUT_DIR / "best_fake_news_model.joblib")

    print(f"\nBest model by test F1-score: {best_name}")
    print("Saved model to:", OUTPUT_DIR / "best_fake_news_model.joblib")
    print("Saved evaluation files in:", OUTPUT_DIR.resolve())

    return best_name, best_model, results_df


# ---------------------------------------------------------------------
# 7. Predict a new article
# ---------------------------------------------------------------------
def predict_news(article, model_path=OUTPUT_DIR / "best_fake_news_model.joblib"):
    """Load the saved pipeline and classify a supplied article."""
    model = joblib.load(model_path)
    cleaned_article = clean_text(article)
    prediction = int(model.predict([cleaned_article])[0])
    label = "REAL" if prediction == 1 else "FAKE"

    print("\nPrediction:", label)

    # Decision score is not a calibrated probability. Show only if available.
    if hasattr(model, "decision_function"):
        score = float(model.decision_function([cleaned_article])[0])
        print(f"Model decision score: {score:.3f} (not a probability)")

    return label


# ---------------------------------------------------------------------
# 8. Main program
# ---------------------------------------------------------------------
# ... all your existing functions (load_dataset, prepare_data, predict_news, etc.) ...

def main():
    raw_data = load_dataset()
    data = prepare_data(raw_data)
    X_train, X_test, y_train, y_test = split_data(data)

    models = build_models()
    best_name, best_model, results = train_and_evaluate(
        models, X_train, X_test, y_train, y_test
    )

    # <-- Add this line inside main()
    joblib.dump(best_model, "fake_news_model.joblib")

    example_article = (
        "The government announced a new policy today, according to "
        "official statements released by the ministry."
    )
    print("\nExample article:")
    print(example_article)
    predict_news(example_article)

    print(
        "\nIMPORTANT: Predictions reflect patterns in the ISOT labels. "
        "They do not prove whether a real-world claim is true."
    )


if __name__ == "__main__":
    main()
