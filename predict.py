
import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Configuration
IMAGE_SIZE = (128, 128)

CLASS_NAMES = ['African', 'Asian']

# Correct model paths
CNN_MODEL_PATH = "models/cnn_model.keras"
ANN_MODEL_PATH = "models/ann_model.keras"


# Load trained models
def load_trained_models():

    if not os.path.exists(CNN_MODEL_PATH):
        raise FileNotFoundError(
            "CNN model not found: " + CNN_MODEL_PATH
        )

    if not os.path.exists(ANN_MODEL_PATH):
        raise FileNotFoundError(
            "ANN model not found: " + ANN_MODEL_PATH
        )

    cnn_model = load_model(CNN_MODEL_PATH)
    ann_model = load_model(ANN_MODEL_PATH)

    print("\nCNN model loaded successfully!")
    print("ANN model loaded successfully!")

    return cnn_model, ann_model


# Preprocess elephant image
def preprocess_image(image_path):

    if not os.path.exists(image_path):
        raise FileNotFoundError(
            "Image not found: " + image_path
        )

    img = image.load_img(
        image_path,
        target_size=IMAGE_SIZE,
        color_mode="rgb"
    )

    img_array = image.img_to_array(img)

    # Do not divide by 255 here.
    # Both trained models contain their own Rescaling layer.

    return img_array


# Predict elephant type
def predict_elephant(model, img_array):

    input_shape = model.input_shape

    if len(input_shape) == 2:
        model_input = img_array.reshape(1, -1)
    else:
        model_input = np.expand_dims(img_array, axis=0)

    prediction = model.predict(
        model_input,
        verbose=0
    )

    if prediction.shape[-1] == 1:

        probability = float(prediction[0][0])

        class_index = (
            1 if probability >= 0.5 else 0
        )

        confidence = (
            probability
            if class_index == 1
            else 1 - probability
        )

    else:

        class_index = int(
            np.argmax(prediction[0])
        )

        confidence = float(
            prediction[0][class_index]
        )

    return (
        CLASS_NAMES[class_index],
        confidence * 100
    )


# Main program
def main():

    print("\n================================")
    print("   ELEPHANT TYPE IDENTIFICATION")
    print("================================")

    try:

        # Load CNN and ANN models
        cnn_model, ann_model = load_trained_models()

        # Get image path
        image_path = input(
            "\nEnter complete elephant image path: "
        ).strip().strip('"')

        # Process image
        img_array = preprocess_image(image_path)

        # CNN prediction
        cnn_result, cnn_confidence = predict_elephant(
            cnn_model,
            img_array
        )

        # ANN prediction
        ann_result, ann_confidence = predict_elephant(
            ann_model,
            img_array
        )

        # Display results
        print("\n================================")
        print("       PREDICTION RESULTS")
        print("================================")

        print("\nCNN MODEL")
        print("Predicted Type:", cnn_result)
        print("Confidence: {:.2f}%".format(cnn_confidence))

        print("\nANN MODEL")
        print("Predicted Type:", ann_result)
        print("Confidence: {:.2f}%".format(ann_confidence))

        print("\n================================")

        if cnn_result == ann_result:

            print("Both models predicted:", cnn_result)

        else:

            print("CNN and ANN predictions are different.")

        print("================================")

    except Exception as e:

        print("\nERROR:", str(e))


if __name__ == "__main__":
    main()

