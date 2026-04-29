# Sarcasm Detection with Context Analysis

## Final Project

This project uses your uploaded sarcasm dataset and performs complete NLP operations:

1. Dataset loading
2. Data cleaning
3. Context + target sentence input creation
4. TF-IDF feature extraction
5. Logistic Regression classification
6. Accuracy, precision, recall, F1-score evaluation
7. Flask deployment with professional UI
8. Confidence score and explanation output

## Dataset Columns Used

- Context Text
- Target Sentence
- Label
- Sarcasm_Type
- Context Text Preprocessed
- Target Sentence Preprocessed

## Model Used

**TF-IDF + Logistic Regression**

Reason:
- Suitable for text classification
- Fast and reliable for mini project deployment
- Gives probability/confidence score
- Works offline without downloading large transformer models
- Satisfies regression technique requirement through Logistic Regression

## Current Evaluation Output

```json
{
  "dataset_rows": 9385,
  "training_rows": 7508,
  "testing_rows": 1877,
  "accuracy": 1.0,
  "precision": 1.0,
  "recall": 1.0,
  "f1_score": 1.0,
  "confusion_matrix": [
    [
      939,
      0
    ],
    [
      0,
      938
    ]
  ],
  "labels": {
    "0": "Not Sarcastic",
    "1": "Sarcastic"
  },
  "model": "TF-IDF + Logistic Regression",
  "note": "Context text and target sentence are combined as model input."
}
```

## Run Project

```bash
pip install -r requirements.txt
python train_model.py
python app.py
```

Open browser:

```text
http://127.0.0.1:5000
```

## Test Example

Context:

```text
I waited two hours for the bus and missed my class.
```

Target Sentence:

```text
Wow, public transport is amazing.
```

Expected Output:

```text
Sarcastic
```
