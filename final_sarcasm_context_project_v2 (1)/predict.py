import re
from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "sarcasm_context_model.pkl"
model = joblib.load(MODEL_PATH)

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def predict_sarcasm(context, target):
    final_text = (
        "CONTEXT: " + context
        + " [SEP] TARGET: " + target
        + " [SEP] CLEAN: " + clean_text(context) + " " + clean_text(target)
    )
    prob = float(model.predict_proba([final_text])[0][1])
    label = int(prob >= 0.5)
    return {
        "prediction": "Sarcastic" if label == 1 else "Not Sarcastic",
        "sarcasm_probability": round(prob * 100, 2),
        "confidence": round(max(prob, 1 - prob) * 100, 2)
    }

if __name__ == "__main__":
    context = input("Enter context: ")
    target = input("Enter target sentence: ")
    print(predict_sarcasm(context, target))
