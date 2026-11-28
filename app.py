
import os
import numpy as np
from flask import Flask, render_template_string, request
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = "uploads"
IMAGE_SIZE = (128, 128)
CLASS_NAMES = ["African", "Asian"]

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load trained models
cnn_model = load_model("models/cnn_model.keras")
ann_model = load_model("models/ann_model.keras")

print("CNN model loaded successfully!")
print("ANN model loaded successfully!")


def preprocess_image(image_path):

    img = image.load_img(
        image_path,
        target_size=IMAGE_SIZE,
        color_mode="rgb"
    )

    img_array = image.img_to_array(img)

    return img_array


def predict_elephant(model, img_array):

    if len(model.input_shape) == 2:
        model_input = img_array.reshape(1, -1)
    else:
        model_input = np.expand_dims(img_array, axis=0)

    prediction = model.predict(model_input, verbose=0)

    if prediction.shape[-1] == 1:

        probability = float(prediction[0][0])

        class_index = 1 if probability >= 0.5 else 0

        confidence = (
            probability if class_index == 1
            else 1 - probability
        )

    else:

        class_index = int(np.argmax(prediction[0]))
        confidence = float(prediction[0][class_index])

    return CLASS_NAMES[class_index], confidence * 100


HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>Elephant Type Identification</title>

    <style>
        body {
            font-family: Arial, sans-serif;
            background: #eef2f3;
            text-align: center;
            padding: 40px;
        }

        .container {
            background: white;
            max-width: 650px;
            margin: auto;
            padding: 30px;
            border-radius: 12px;
            box-shadow: 0 0 12px #cccccc;
        }

        h1 {
            color: #245c45;
        }

        input {
            margin: 20px;
        }

        button {
            background: #245c45;
            color: white;
            padding: 12px 25px;
            border: none;
            border-radius: 6px;
            cursor: pointer;
        }

        button:hover {
            background: #173e30;
        }

        .result {
            background: #e9f5ed;
            padding: 15px;
            margin-top: 20px;
            border-radius: 8px;
        }

        img {
            max-width: 300px;
            margin-top: 20px;
            border-radius: 8px;
        }

        .error {
            color: red;
        }
    </style>
</head>

<body>

<div class="container">

    <h1>Elephant Type Identification</h1>

    <p>Upload an elephant image to identify its type.</p>

    <form method="POST" enctype="multipart/form-data">

        <input type="file" name="elephant_image"
               accept="image/*" required>

        <br>

        <button type="submit">Identify Elephant</button>

    </form>

    {% if image_url %}

        <h3>Uploaded Image</h3>

        <img src="{{ image_url }}" alt="Uploaded elephant">

    {% endif %}

    {% if cnn_result %}

        <div class="result">

            <h2>CNN Model Results</h2>

            <p>Predicted Type: <b>{{ cnn_result }}</b></p>

            <p>Confidence: {{ "%.2f"|format(cnn_confidence) }}%</p>

        </div>

        <div class="result">

            <h2>ANN Model Results</h2>

            <p>Predicted Type: <b>{{ ann_result }}</b></p>

            <p>Confidence: {{ "%.2f"|format(ann_confidence) }}%</p>

        </div>

        <div class="result">

            <h3>Model Comparison</h3>

            <p>{{ comparison }}</p>

        </div>

    {% endif %}

    {% if error %}

        <p class="error">{{ error }}</p>

    {% endif %}

</div>

</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():

    cnn_result = None
    ann_result = None
    cnn_confidence = None
    ann_confidence = None
    image_url = None
    comparison = None
    error = None

    if request.method == "POST":

        uploaded_file = request.files.get("elephant_image")

        if not uploaded_file or uploaded_file.filename == "":
            error = "Please select an elephant image."

        else:

            filename = secure_filename(uploaded_file.filename)

            if not filename:
                error = "Invalid image filename."

            else:

                extension = os.path.splitext(filename)[1].lower()

                if extension not in [".jpg", ".jpeg", ".png", ".bmp"]:
                    error = "Please upload JPG, JPEG, PNG or BMP images."

                else:

                    image_path = os.path.join(
                        UPLOAD_FOLDER,
                        filename
                    )

                    uploaded_file.save(image_path)

                    try:

                        img_array = preprocess_image(image_path)

                        cnn_result, cnn_confidence = predict_elephant(
                            cnn_model,
                            img_array
                        )

                        ann_result, ann_confidence = predict_elephant(
                            ann_model,
                            img_array
                        )

                        if cnn_result == ann_result:
                            comparison = (
                                "Both models predicted " + cnn_result
                            )
                        else:
                            comparison = (
                                "CNN and ANN produced different predictions."
                            )

                        image_url = "/uploads/" + filename

                    except Exception as e:

                        error = "Prediction error: " + str(e)

    return render_template_string(
        HTML_PAGE,
        cnn_result=cnn_result,
        ann_result=ann_result,
        cnn_confidence=cnn_confidence,
        ann_confidence=ann_confidence,
        image_url=image_url,
        comparison=comparison,
        error=error
    )


@app.route("/uploads/<filename>")
def uploaded_image(filename):

    from flask import send_from_directory

    return send_from_directory(
        UPLOAD_FOLDER,
        filename
    )


if __name__ == "__main__":

    app.run(
        debug=False,
        host="127.0.0.1",
        port=5000
    )
