from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import base64

# Inisialisasi Flask
app = Flask(__name__)
CORS(app)

# Load model (pastikan file .h5 ada di folder yang sama)
model = tf.keras.models.load_model("final_model_DenseNet121.h5")

# Endpoint root
@app.route('/')
def home():
    return "Flask API aktif! Gunakan endpoint /predict untuk prediksi."

# Endpoint prediksi
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        # Decode base64 image
        image_data = base64.b64decode(data['image'])
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        image = image.resize((224, 224))

        # Preprocessing
        img_array = np.expand_dims(np.array(image) / 255.0, axis=0)

        # Prediksi
        prediction = model.predict(img_array)
        label = int(np.argmax(prediction, axis=1)[0])
        confidence = float(np.max(prediction))

        return jsonify({
            "label": label,
            "confidence": confidence
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    # Jalankan Flask di host publik (agar bisa diakses dari luar saat deploy)
    app.run(host="0.0.0.0", port=5000)
