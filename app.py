
import os
import uuid

from flask import Flask, render_template, request, url_for
from werkzeug.utils import secure_filename

from predict import load_trained_models, predict_elephant


# ==========================================
# FLASK APPLICATION CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


# ==========================================
# LOAD FIVE TRAINED MODELS
# ==========================================

print("\nStarting Elephant Type Identification Website...")

try:
    trained_models = load_trained_models()
    model_error = None
    print("\nAll five models loaded successfully!")

except Exception as error:
    trained_models = None
    model_error = str(error)
    print("\nModel loading failed:", error)


# ==========================================
# CHECK IMAGE EXTENSION
# ==========================================

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


# ==========================================
# HOME PAGE AND IMAGE PREDICTION
# ==========================================

@app.route("/", methods=["GET", "POST"])
def home():

    results = None
    image_url = None
    error = None

    if request.method == "POST":

        if "elephant_image" not in request.files:
            error = "Please select an elephant image."

        else:
            file = request.files["elephant_image"]

            if file.filename == "":
                error = "No image selected."

            elif not allowed_file(file.filename):
                error = "Upload only JPG, JPEG or PNG images."

            elif trained_models is None:
                error = "Models could not be loaded: " + str(model_error)

            else:
                try:
                    safe_name = secure_filename(file.filename)

                    unique_name = uuid.uuid4().hex + "_" + safe_name

                    image_path = os.path.join(
                        app.config["UPLOAD_FOLDER"],
                        unique_name
                    )

                    file.save(image_path)

                    results = predict_elephant(
                        image_path,
                        trained_models
                    )

                    image_url = url_for(
                        "static",
                        filename="uploads/" + unique_name
                    )

                except Exception as exception:
                    error = "Prediction error: " + str(exception)

    return render_template(
        "index.html",
        results=results,
        image_url=image_url,
        error=error
    )


# ==========================================
# MODEL COMPARISON PAGE
# ==========================================

@app.route("/comparison")
def comparison():

    return render_template("comparison.html")


# ==========================================
# RUN FLASK APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )

