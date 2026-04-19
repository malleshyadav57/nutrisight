"""
NutriSight AI — Model Server v2.0
===================================
Serves:
  GET  /          → index.html
  GET  /<path>    → static files
  POST /predict          → image-based malnutrition detection
  POST /predict_patient  → tabular clinical data assessment
  GET  /health    → health check
"""

import os, sys, warnings, io, base64
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore")

import numpy as np
from PIL import Image
import tensorflow as tf
import joblib
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

BASE_DIR   = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "malnutrition_model.keras")
IMG_SIZE   = (224, 224)
CLASS_NAMES = ["Healthy", "Malnourished"]

TABULAR_MODEL_PATH   = os.path.join(BASE_DIR, "tabular_model.pkl")
TABULAR_ENCODER_PATH = os.path.join(BASE_DIR, "tabular_encoder.pkl")
TABULAR_FEATURES_PATH = os.path.join(BASE_DIR, "tabular_features.pkl")

# ─────────────────────────────────────────────
# Load Image Model
# ─────────────────────────────────────────────
print(f"[*] Loading image model from {MODEL_PATH} ...")
if not os.path.exists(MODEL_PATH):
    print(f"[!] Image model not found at {MODEL_PATH}. Please run train_model.py first.")
    image_model = None
else:
    image_model = tf.keras.models.load_model(MODEL_PATH)
    print("    Image model loaded.")

# ─────────────────────────────────────────────
# Load Tabular Model
# ─────────────────────────────────────────────
tabular_model   = None
tabular_encoder = None
tabular_scaler  = None
feature_cols    = None

if all(os.path.exists(p) for p in [TABULAR_MODEL_PATH, TABULAR_ENCODER_PATH, TABULAR_FEATURES_PATH]):
    print("[*] Loading tabular model ...")
    tabular_model    = joblib.load(TABULAR_MODEL_PATH)
    tabular_encoder  = joblib.load(TABULAR_ENCODER_PATH)
    meta             = joblib.load(TABULAR_FEATURES_PATH)
    tabular_scaler   = meta["scaler"]
    feature_cols     = meta["features"]
    print(f"    Tabular model loaded. Classes: {list(tabular_encoder.classes_)}")
else:
    print("[!] Tabular model not found. Run train_tabular_model.py first.")

# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(".", "index.html")

@app.route("/<path:path>")
def static_files(path):
    return send_from_directory(".", path)

# ── Image-based prediction ───────────────────
@app.route("/predict", methods=["POST"])
def predict():
    if image_model is None:
        return jsonify({"error": "Image model not loaded. Run train_model.py first."}), 503
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400

        file     = request.files["image"]
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize(IMG_SIZE)
        arr = np.array(img, dtype=np.float32) / 255.0
        arr = np.expand_dims(arr, axis=0)

        prob = float(image_model.predict(arr, verbose=0).squeeze())

        if prob >= 0.5:
            label      = "Malnourished"
            confidence = prob * 100
        else:
            label      = "Healthy"
            confidence = (1 - prob) * 100

        return jsonify({
            "status":     "success",
            "prediction": label,
            "confidence": round(confidence, 2),
            "raw_prob":   round(prob, 4)
        })

    except Exception as e:
        print(f"[!] Image prediction error: {e}")
        return jsonify({"error": str(e)}), 500

# ── Tabular / patient data prediction ────────
@app.route("/predict_patient", methods=["POST"])
def predict_patient():
    if tabular_model is None or tabular_encoder is None:
        return jsonify({"error": "Tabular model not loaded. Run train_tabular_model.py first."}), 503

    try:
        data = request.get_json(force=True)

        # Required fields
        age_months = float(data.get("age_months", 0))
        sex        = str(data.get("sex", "M")).upper()
        weight_kg  = float(data.get("weight_kg", 0))
        height_cm  = float(data.get("height_cm", 0))
        muac_cm    = float(data.get("muac_cm", 13.0))
        edema      = int(data.get("edema", 0))

        # WHZ / HAZ — use provided or compute approximation
        # WHO LMS approximation: z = (measurement / median) - 1) / sigma
        # Simplified for production: use linear regression approximation
        if "whz" in data and data["whz"] is not None:
            whz = float(data["whz"])
        else:
            # Approximate WHZ: weight vs expected weight for height/age
            expected_wt = 3.3 + 0.18 * age_months - 0.001 * age_months ** 2
            whz = round((weight_kg - expected_wt) / max(expected_wt * 0.12, 0.5), 2)
            whz = max(-5.0, min(5.0, whz))

        if "haz" in data and data["haz"] is not None:
            haz = float(data["haz"])
        else:
            expected_ht = 47 + 1.2 * age_months - 0.008 * age_months ** 2
            haz = round((height_cm - expected_ht) / max(expected_ht * 0.027, 1.0), 2)
            haz = max(-5.0, min(5.0, haz))

        sex_enc = 1 if sex == "M" else 0

        features = np.array([[
            age_months, sex_enc, weight_kg, height_cm, muac_cm, whz, haz, edema
        ]], dtype=np.float32)

        X_scaled = tabular_scaler.transform(features)

        pred_label_enc = tabular_model.predict(X_scaled)[0]
        pred_label     = tabular_encoder.inverse_transform([pred_label_enc])[0]

        # Confidence from predict_proba if available
        try:
            proba    = tabular_model.predict_proba(X_scaled)[0]
            conf     = float(np.max(proba) * 100)
            all_proba = {
                cls: round(float(p) * 100, 1)
                for cls, p in zip(tabular_encoder.classes_, proba)
            }
        except Exception:
            conf      = 95.0
            all_proba = {pred_label: 95.0}

        # Risk level
        risk_map = {
            "SAM":     "critical",
            "MAM":     "moderate",
            "Stunted": "mild",
            "Normal":  "normal",
        }
        risk_level = risk_map.get(pred_label, "moderate")

        # Clinical recommendation
        recs = {
            "SAM": "Immediate therapeutic intervention required. Initiate RUTF (92 kcal/kg/day) per WHO SAM protocol. Refer to a Nutrition Rehabilitation Centre (NRC) for inpatient management. Monitor for hypoglycaemia, hypothermia, and electrolyte imbalance.",
            "MAM": "Supplementary feeding recommended. Enroll in a Supplementary Feeding Programme (SFP). Provide micronutrient-fortified blended foods. Monthly MUAC and weight monitoring. Follow up in 4 weeks.",
            "Stunted": "Chronic nutritional deficiency detected. Improve dietary quality and diversity. Ensure adequate protein, zinc, and iron intake. Reinforce exclusive breastfeeding (if < 6 months). Deworming if not recently done.",
            "Normal": "Child is within normal nutritional parameters. Continue routine growth monitoring. Maintain a balanced, age-appropriate diet. Next assessment in 3 months.",
        }
        recommendation = recs.get(pred_label, "Consult a healthcare professional for further evaluation.")

        return jsonify({
            "status":         "success",
            "nutritional_status": pred_label,
            "risk_level":     risk_level,
            "confidence":     round(conf, 1),
            "all_probabilities": all_proba,
            "computed_whz":   whz,
            "computed_haz":   haz,
            "recommendation": recommendation
        })

    except Exception as e:
        print(f"[!] Patient prediction error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status":          "healthy",
        "image_model":     image_model is not None,
        "tabular_model":   tabular_model is not None,
    })

# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("[*] Starting NutriSight AI server on http://localhost:5000 ...")
    app.run(host="0.0.0.0", port=5000, debug=False)
