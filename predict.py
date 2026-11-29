
import os
import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess


# ==========================================
# ELEPHANT TYPE IDENTIFICATION
# FIVE MODEL PREDICTION SYSTEM
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CLASS_NAMES = ["African", "Asian"]

MODEL_PATHS = {
    "ANN": "ann_implementation.keras",
    "CNN": "cnn_implementation.keras",
    "Custom ConvNet": "convnet_model.keras",
    "EfficientNetB0": "efficientnet_model.keras",
    "ResNet50": "resnet50_elephant_model.keras"
}


# ==========================================
# LOAD ALL FIVE TRAINED MODELS
# ==========================================

def load_trained_models():

    loaded_models = {}

    print("\nLoading Five Trained Models...")

    for model_name, model_file in MODEL_PATHS.items():

        model_path = os.path.join(BASE_DIR, model_file)

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model file not found: {model_path}"
            )

        loaded_models[model_name] = tf.keras.models.load_model(
            model_path,
            compile=False
        )

        print(f"{model_name} loaded successfully!")

    return loaded_models


# ==========================================
# PREPARE IMAGE
# ==========================================

def prepare_image(image_path, model_name):

    if not os.path.exists(image_path):
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    if model_name == "Custom ConvNet" or model_name == "EfficientNetB0":
        img_size = (224, 224)
    else:
        img_size = (128, 128)

    img = image.load_img(
        image_path,
        target_size=img_size
    )

    img_array = image.img_to_array(img)

    img_array = np.expand_dims(img_array, axis=0)

    # ANN and CNN preprocessing
    if model_name in ["ANN", "CNN"]:
        img_array = img_array / 255.0

    # Custom ConvNet preprocessing
    elif model_name == "Custom ConvNet":
        img_array = img_array / 255.0

    # EfficientNetB0 preprocessing
    elif model_name == "EfficientNetB0":
        img_array = efficientnet_preprocess(img_array)

    # ResNet50 preprocessing
    elif model_name == "ResNet50":
        img_array = resnet_preprocess(img_array)

    return img_array


# ==========================================
# PREDICT ELEPHANT TYPE
# ==========================================

def predict_elephant(image_path, loaded_models):

    results = {}

    print("\n======================================")
    print("ELEPHANT TYPE PREDICTION RESULTS")
    print("======================================")

    for model_name, model in loaded_models.items():

        print(f"\nPredicting using {model_name}...")

        processed_image = prepare_image(
            image_path,
            model_name
        )

        prediction = model.predict(
            processed_image,
            verbose=0
        )

        probability = float(np.asarray(prediction).reshape(-1)[0])

        if probability >= 0.5:
            predicted_class = "Asian"
            confidence = probability * 100
        else:
            predicted_class = "African"
            confidence = (1 - probability) * 100

        results[model_name] = {
            "prediction": predicted_class,
            "confidence": round(confidence, 2)
        }

        print("Predicted Type:", predicted_class)
        print("Confidence:", round(confidence, 2), "%")

    print("\n======================================")
    print("ALL FIVE MODELS COMPLETED")
    print("======================================")

    return results


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    models_loaded = load_trained_models()

    test_image = input(
        "\nEnter the complete elephant image path: "
    ).strip().strip('"')

    prediction_results = predict_elephant(
        test_image,
        models_loaded
    )

    print("\nFINAL MODEL COMPARISON")

    for model_name, result in prediction_results.items():

        print(
            f"{model_name}: "
            f"{result['prediction']} "
            f"({result['confidence']}%)"
        )

