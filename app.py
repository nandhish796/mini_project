from flask import Flask, request, render_template, jsonify
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image
import io, os, base64

# -----------------------------
# Load model
# -----------------------------
model = load_model("train_model3.h5")

# Correct class order from training
classes = ["10", "100", "20", "200", "50", "500", "no_note"]

# -----------------------------
# Flask setup
# -----------------------------
app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# -----------------------------
# Preprocess image
# -----------------------------
def preprocess_image(img_pil):
    """Resize and normalize image for the model"""
    img = img_pil.convert("RGB").resize((224, 224))
    arr = np.asarray(img, dtype=np.float32)/255.0
    arr = np.expand_dims(arr, axis=0)
    return arr

# -----------------------------
# Detect mostly empty frames
# -----------------------------
def is_frame_empty(img_pil, threshold=5):
    gray = img_pil.convert("L")
    arr = np.asarray(gray)
    return np.std(arr) < threshold

# -----------------------------
# Predict helper
# -----------------------------
def predict_from_pil(img_pil, for_camera=False):
    if for_camera and is_frame_empty(img_pil):
        return "No note", 0.0

    x = preprocess_image(img_pil)
    preds = model.predict(x)
    idx = np.argmax(preds)
    predicted = classes[idx]
    confidence = float(preds[0][idx])

    # Confidence threshold
    threshold = 0.3 if for_camera else 0.7
    if predicted == "no_note" or confidence < threshold:
        return "No note", confidence

    return predicted, confidence

# -----------------------------
# Routes
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")

# ---- Upload prediction ----
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return render_template("index.html", prediction_text="⚠️ No file uploaded")

    file = request.files["file"]
    if file.filename == "":
        return render_template("index.html", prediction_text="⚠️ No file selected")

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    img = Image.open(filepath)
    predicted, conf = predict_from_pil(img, for_camera=False)

    if predicted == "No note":
        result = "No currency note detected"
    else:
        result = f"Predicted Note: ₹{predicted}  (Confidence: {conf:.2f})"

    return render_template("index.html", prediction_text=result, uploaded_image=filepath)

# ---- Camera/live prediction ----
@app.route("/predict_frame", methods=["POST"])
def predict_frame():
    data = request.get_json()
    image_data = data["image"].split(",")[1]
    img_bytes = base64.b64decode(image_data)
    img_pil = Image.open(io.BytesIO(img_bytes))

    predicted, conf = predict_from_pil(img_pil, for_camera=True)
    return jsonify({"prediction": predicted, "confidence": conf})

# -----------------------------
# Run Flask
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)
