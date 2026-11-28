
import os
import json
import time
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout,
    BatchNormalization
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint


# Dataset paths
DATASET_DIR = r"C:\Users\Gayatri\Downloads\archive\dataset"

TRAIN_DIR = os.path.join(DATASET_DIR, "train")
TEST_DIR = os.path.join(DATASET_DIR, "test")

# Project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Model settings
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 15

MODEL_PATH = os.path.join(BASE_DIR, "convnet_model.keras")
RESULT_PATH = os.path.join(BASE_DIR, "convnet_results.json")


# Check dataset folders
if not os.path.exists(TRAIN_DIR):
    raise FileNotFoundError(f"Training folder not found: {TRAIN_DIR}")

if not os.path.exists(TEST_DIR):
    raise FileNotFoundError(f"Testing folder not found: {TEST_DIR}")


# Data preprocessing
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2,
    rotation_range=15,
    zoom_range=0.2,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(
    rescale=1.0 / 255
)


# Load training data
train_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="training",
    shuffle=True,
    seed=42
)


# Load validation data
val_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="validation",
    shuffle=False
)


# Load testing data
test_data = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)


print("\nClass Indices:", train_data.class_indices)


# Build Custom ConvNet
model = Sequential([
    tf.keras.Input(shape=(224, 224, 3)),

    # Convolution Block 1
    Conv2D(32, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),

    # Convolution Block 2
    Conv2D(64, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),

    # Convolution Block 3
    Conv2D(128, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),

    # Convolution Block 4
    Conv2D(256, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),

    # Classification layers
    Flatten(),
    Dense(256, activation="relu"),
    Dropout(0.5),
    Dense(1, activation="sigmoid")
])


# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)


print("\nCustom ConvNet Model Summary:")
model.summary()


# Callbacks
callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    ),

    ModelCheckpoint(
        MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    )
]


# Train model
print("\nStarting Custom ConvNet Training...")

start_time = time.time()

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=callbacks
)

training_time = time.time() - start_time


# Load best model
best_model = tf.keras.models.load_model(MODEL_PATH)


# Evaluate model
print("\nEvaluating Custom ConvNet...")

test_loss, test_accuracy = best_model.evaluate(test_data)


# Display results
print("\n========== Custom ConvNet Results ==========")

print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
print(f"Training Time: {training_time:.2f} seconds")


# Save results
results = {
    "model": "Custom ConvNet",
    "test_loss": float(test_loss),
    "test_accuracy": float(test_accuracy),
    "test_accuracy_percentage": float(test_accuracy * 100),
    "training_time_seconds": float(training_time),
    "class_indices": train_data.class_indices,
    "epochs_completed": len(history.history["loss"]),
    "image_size": list(IMG_SIZE)
}

with open(RESULT_PATH, "w") as file:
    json.dump(results, file, indent=4)


# Save trained model
best_model.save(MODEL_PATH)

print("\nModel saved:", MODEL_PATH)
print("Results saved:", RESULT_PATH)

print("\nCustom ConvNet Training Completed Successfully!")
