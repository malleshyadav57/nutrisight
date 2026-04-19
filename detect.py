"""
NutriSight AI — Malnutrition Detection Inference
=================================================
Usage:
    python detect.py --image path/to/image.jpg
    python detect.py --image path/to/image.jpg --model malnutrition_model.keras
"""

import os, sys, warnings, argparse
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore")

import numpy as np
from PIL import Image
import tensorflow as tf

# ─────────────────────────────────────────────
# Defaults
# ─────────────────────────────────────────────
DEFAULT_MODEL = os.path.join(os.path.dirname(__file__), "malnutrition_model.keras")
IMG_SIZE      = (224, 224)
CLASS_NAMES   = ["Healthy", "Malnourished"]   # index 0 → Healthy, 1 → Malnourished

# ─────────────────────────────────────────────
# Argument parsing
# ─────────────────────────────────────────────
parser = argparse.ArgumentParser(description="NutriSight Malnutrition Detector")
parser.add_argument("--image", required=True, help="Path to the input image")
parser.add_argument("--model", default=DEFAULT_MODEL,
                    help="Path to the trained Keras model (default: malnutrition_model.keras)")
args = parser.parse_args()

# ─────────────────────────────────────────────
# Validate paths
# ─────────────────────────────────────────────
if not os.path.isfile(args.image):
    print(f"❌ Image not found: {args.image}")
    sys.exit(1)

if not os.path.isfile(args.model):
    print(f"❌ Model not found: {args.model}")
    print("   Please run  train_model.py  first to train and save the model.")
    sys.exit(1)

# ─────────────────────────────────────────────
# Load model
# ─────────────────────────────────────────────
print(f"\n🔍 Loading model: {args.model}")
model = tf.keras.models.load_model(args.model)

# ─────────────────────────────────────────────
# Preprocess image
# ─────────────────────────────────────────────
img = Image.open(args.image).convert("RGB").resize(IMG_SIZE)
arr = np.array(img, dtype=np.float32) / 255.0   # normalize [0,1]
arr = np.expand_dims(arr, axis=0)                # add batch dim

# ─────────────────────────────────────────────
# Predict
# ─────────────────────────────────────────────
prob = float(model.predict(arr, verbose=0).squeeze())   # sigmoid output

# prob is P(Malnourished) because class index 1 = Malnourished
# ImageDataGenerator sorts alphabetically: Healthy=0, Malnourished=1
if prob >= 0.5:
    label      = "Malnourished"
    confidence = prob * 100
    emoji      = "⚠️ "
else:
    label      = "Healthy"
    confidence = (1 - prob) * 100
    emoji      = "✅"

# ─────────────────────────────────────────────
# Output
# ─────────────────────────────────────────────
print(f"\n{'='*45}")
print(f"  Image : {os.path.basename(args.image)}")
print(f"  {emoji} Predicted : {label}")
print(f"  📊 Confidence : {confidence:.1f}%")
print(f"{'='*45}\n")

# Also print raw probabilities for transparency
print(f"  Raw probabilities:")
print(f"   Healthy      : {(1-prob)*100:.1f}%")
print(f"   Malnourished : {prob*100:.1f}%\n")
