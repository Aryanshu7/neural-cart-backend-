from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image

app = Flask(__name__)

# Load model
model = tf.keras.models.load_model("keras_model.h5", compile=False)

# Load labels
def load_labels():
    labels = []
    with open("labels.txt") as f:
        for line in f:
            label = line.strip().split(" ",1)[-1]
            labels.append(label.lower().replace(" ",""))
    return labels

class_names = load_labels()

# Prices
prices = {
    "maggie":14,
    "soap":25,
    "lays":20,
    "oreo":30,
    "cocacola":40
}

# API route
@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["image"]

    image = Image.open(file).convert("RGB").resize((224,224))
    image = (np.array(image)/127.5)-1
    image = np.reshape(image,(1,224,224,3))

    prediction = model.predict(image)
    index = np.argmax(prediction)

    label = class_names[index]
    confidence = float(prediction[0][index])

    return jsonify({
        "label": label,
        "confidence": confidence,
        "price": prices.get(label, 0)
    })

# Run server
if __name__ == "__main__":
    app.run(debug=True)