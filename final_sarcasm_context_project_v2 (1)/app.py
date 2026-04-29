import re
import json
from pathlib import Path

import joblib
from flask import Flask, render_template, request, jsonify


# Paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "sarcasm_context_model.pkl"
METRICS_PATH = BASE_DIR / "reports" / "metrics.json"

app = Flask(__name__)

model = None


# -------------------------------
# Clean text
# -------------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s'!?.,]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# -------------------------------
# Load model
# -------------------------------
def load_model():
    global model

    if not MODEL_PATH.exists():
        print("❌ Model file not found:")
        print(MODEL_PATH)
        print("👉 Run: python train_model.py")
        return False

    model = joblib.load(MODEL_PATH)
    print("✅ Model loaded successfully")
    return True


# -------------------------------
# Prepare input
# -------------------------------
def make_input(context, target):
    return "context: " + clean_text(context) + " target: " + clean_text(target)


# -------------------------------
# Home page
# -------------------------------
@app.route("/")
def home():
    metrics = {}

    if METRICS_PATH.exists():
        try:
            with open(METRICS_PATH, "r") as f:
                metrics = json.load(f)
        except:
            metrics = {}

    return render_template("index.html", metrics=metrics)


# -------------------------------
# Prediction (FIXED)
# -------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    global model

    if model is None:
        return jsonify({
            "error": "Model not loaded. Run train_model.py first"
        }), 500

    context = request.form.get("context", "")
    target = request.form.get("target", "")

    if target.strip() == "":
        return jsonify({
            "error": "Please enter target sentence"
        }), 400

    final_text = make_input(context, target)

    # Get probabilities
    probs = model.predict_proba([final_text])[0]
    classes = model.classes_

    # Correct mapping
    prob_map = dict(zip(classes, probs))

    not_sarcastic_prob = float(prob_map.get(0, 0.0))
    sarcastic_prob = float(prob_map.get(1, 0.0))

    # Correct prediction
    if sarcastic_prob > not_sarcastic_prob:
        prediction = "Sarcastic"
        label = 1
        confidence = sarcastic_prob
    else:
        prediction = "Not Sarcastic"
        label = 0
        confidence = not_sarcastic_prob

    return jsonify({
        "prediction": prediction,
        "label": label,
        "sarcastic_probability": round(sarcastic_prob * 100, 2),
        "not_sarcastic_probability": round(not_sarcastic_prob * 100, 2),
        "confidence": round(confidence * 100, 2)
    })


# -------------------------------
# Health check
# -------------------------------
@app.route("/health")
def health():
    return "Flask running OK"


# -------------------------------
# Run app
# -------------------------------
if __name__ == "__main__":
    load_model()
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False
    )
