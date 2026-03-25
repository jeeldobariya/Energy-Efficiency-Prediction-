import os
import pickle
import numpy as np
import torch
from flask import Flask, request, jsonify, render_template
from model import EnergyNet

app = Flask(__name__)

# Load model and scaler once at startup
try:
    model = EnergyNet()
    model.load_state_dict(torch.load("model.pth", map_location="cpu"))
    model.eval()
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    MODEL_LOADED = True
    print("Model loaded successfully.")
except Exception as e:
    MODEL_LOADED = False
    print(f"WARNING: Model not loaded — {e}")

FEATURE_KEYS = [
    "relative_compactness", "surface_area", "wall_area", "roof_area",
    "overall_height", "orientation", "glazing_area", "glazing_distribution"
]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if not MODEL_LOADED:
        return jsonify({"error": "Model not available. Check build logs."}), 503
    try:
        data = request.get_json(force=True)
        features = [float(data[k]) for k in FEATURE_KEYS]
        X = np.array([features])
        X_scaled = scaler.transform(X)
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
        with torch.no_grad():
            pred = model(X_tensor)
        return jsonify({
            "heating_load": round(float(pred[0][0]), 2),
            "cooling_load": round(float(pred[0][1]), 2),
            "unit": "kWh/m²"
        })
    except KeyError as e:
        return jsonify({"error": f"Missing field: {e}"}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": MODEL_LOADED})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
