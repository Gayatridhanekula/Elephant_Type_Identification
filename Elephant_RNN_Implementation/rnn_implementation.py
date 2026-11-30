
# RNN Implementation
# Elephant Type Identification
# African and Asian Elephant Classification

import os
import json
import tensorflow as tf
from tensorflow.keras import layers, models

# ==========================================
# 1. DATASET PATHS
# ==========================================

TRAIN_DIR = r"C:\Users\Gayatri\Downloads\archive\dataset\train"
TEST_DIR = r"C:\Users\Gayatri\Downloads\archive\dataset\test"

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 10

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

print("Loading Elephant Dataset...")

# ==========================================
# 2. LOAD TRAINING DATASET
# ==========================================

train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=True
)

# Save class names before applying map()
class_names = train_dataset.class_names

# ==========================================
# 3. LOAD VALIDATION DATASET
# ==========================================

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=True
)

# ==========================================
# 4. LOAD TEST DATASET
# ==========================================

test_dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)

print("\nClass Names:", class_names)

# ==========================================
# 5. PREPROCESS IMAGES FOR RNN
# ==========================================

def preprocess_images(images, labels):
    images = tf.cast(images, tf.float32) / 255.0

    # Convert image rows into sequences
    images = tf.reshape(images, (-1, 128, 384))

    return images, labels


train_dataset = train_dataset.map(preprocess_images)
validation_dataset = validation_dataset.map(preprocess_images)
test_dataset = test_dataset.map(preprocess_images)

# ==========================================
# 6. BUILD RNN MODEL
# ==========================================

rnn_model = models.Sequential([

    layers.Input(shape=(128, 384)),

    layers.SimpleRNN(
        64,
        activation="tanh"
    ),

    layers.Dense(64, activation="relu"),

    layers.Dropout(0.3),

    layers.Dense(1, activation="sigmoid")
])

# ==========================================
# 7. COMPILE RNN MODEL
# ==========================================

rnn_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nRNN MODEL ARCHITECTURE")
rnn_model.summary()

# ==========================================
# 8. TRAIN RNN MODEL
# ==========================================

print("\nTraining RNN Model...")

history = rnn_model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=EPOCHS
)

# ==========================================
# 9. EVALUATE RNN MODEL
# ==========================================

print("\nEvaluating RNN Model...")

loss, accuracy = rnn_model.evaluate(test_dataset)

# ==========================================
# 10. DISPLAY RESULTS
# ==========================================

print("\n========== RNN RESULTS ==========")
print("Test Loss:", round(loss, 4))
print("Test Accuracy:", round(accuracy * 100, 2), "%")

# ==========================================
# 11. SAVE TRAINED MODEL
# ==========================================

rnn_model.save("models/rnn_model.keras")

print("\nRNN Model Saved Successfully!")

# ==========================================
# 12. SAVE TRAINING RESULTS
# ==========================================

results = {
    "model": "Simple RNN",
    "epochs": EPOCHS,
    "test_loss": float(loss),
    "test_accuracy": float(accuracy),
    "test_accuracy_percentage": round(float(accuracy) * 100, 2),
    "class_names": class_names,
    "history": {
        "accuracy": [float(x) for x in history.history["accuracy"]],
        "val_accuracy": [float(x) for x in history.history["val_accuracy"]],
        "loss": [float(x) for x in history.history["loss"]],
        "val_loss": [float(x) for x in history.history["val_loss"]]
    }
}

with open("results/rnn_results.json", "w") as file:
    json.dump(results, file, indent=4)

print("RNN Results Saved Successfully!")
print("\nRNN Implementation Completed Successfully!")
