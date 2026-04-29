import re
import json
from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.utils import resample
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "sarcasm_preprocessed.csv"
MODEL_PATH = BASE_DIR / "models" / "sarcasm_context_model.pkl"
REPORT_DIR = BASE_DIR / "reports"


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s'!?.,]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def make_input(row):
    context = clean_text(row["Context Text"])
    target = clean_text(row["Target Sentence"])
    return f"context: {context} target: {target}"


def main():
    MODEL_PATH.parent.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    df = df.dropna(subset=["Context Text", "Target Sentence", "Label"])
    df["Label"] = df["Label"].astype(int)

    # Balance dataset
    sarcastic = df[df["Label"] == 1]
    not_sarcastic = df[df["Label"] == 0]

    min_count = min(len(sarcastic), len(not_sarcastic))

    sarcastic_balanced = resample(
        sarcastic,
        replace=False,
        n_samples=min_count,
        random_state=42
    )

    not_sarcastic_balanced = resample(
        not_sarcastic,
        replace=False,
        n_samples=min_count,
        random_state=42
    )

    df = pd.concat([sarcastic_balanced, not_sarcastic_balanced])
    df = df.sample(frac=1, random_state=42)

    X = df.apply(make_input, axis=1)
    y = df["Label"]

    print("Dataset balanced:")
    print(y.value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("features", FeatureUnion([
            ("word_tfidf", TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 3),
                max_features=70000,
                min_df=2,
                sublinear_tf=True
            )),
            ("char_tfidf", TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 6),
                max_features=40000,
                min_df=2,
                sublinear_tf=True
            ))
        ])),
        ("classifier", LogisticRegression(
            max_iter=8000,
            C=1.2,
            class_weight="balanced",
            solver="liblinear"
        ))
    ])

    print("Training started...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1_score": round(f1_score(y_test, y_pred), 4),
        "threshold": 0.75
    }

    joblib.dump(model, MODEL_PATH)

    with open(REPORT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    with open(REPORT_DIR / "classification_report.txt", "w") as f:
        f.write(classification_report(
            y_test,
            y_pred,
            target_names=["Not Sarcastic", "Sarcastic"]
        ))

    print("Model saved:", MODEL_PATH)
    print(metrics)


if __name__ == "__main__":
    main()
