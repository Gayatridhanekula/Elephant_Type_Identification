
import os
import json
import time
import tensorflow as tf

from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator


# Dataset paths
DATASET_DIR = r"C:\Users\Gayatri\Downloads\archive\dataset"

TRAIN_DIR = os.path.join(DATASET_DIR, "train")
TEST_DIR = os.path.join(DATASET_DIR, "test")

# Model settings
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 15

# Output paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "efficientnet_model.keras")
RESULT_PATH = os.path.join(BASE_DIR, "efficientnet_results.json")


# Check dataset folders
if not os.path.exists(TRAIN_DIR):
    raise FileNotFoundError(f"Training folder not found: {TRAIN_DIR}")

if not os.path.exists(TEST_DIR):
    raise FileNotFoundError(f"Testing folder not found: {TEST_DIR}")


# Data preprocessing
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)


# Training dataset
train_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="training",
    shuffle=True,
    seed=42
)


# Validation dataset
val_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="validation",
    shuffle=False
)


# Testing dataset
test_data = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)


print("\nClass Indices:", train_data.class_indices)


# Load pretrained EfficientNetB0
print("\nLoading EfficientNetB0...")

base_model = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze pretrained layers
base_model.trainable = False


# Build model
inputs = tf.keras.Input(shape=(224, 224, 3))

x = base_model(inputs, training=False)
x = GlobalAveragePooling2D()(x)
x = Dropout(0.3)(x)

outputs = Dense(1, activation="sigmoid")(x)

model = Model(inputs, outputs)


# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)


print("\nEfficientNetB0 Model Summary:")
model.summary()


# Training callbacks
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
print("\nStarting EfficientNetB0 Training...")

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
print("\nEvaluating EfficientNetB0 Model...")

test_loss, test_accuracy = best_model.evaluate(test_data)


# Display results
print("\n========== EfficientNetB0 Results ==========")

print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
print(f"Training Time: {training_time:.2f} seconds")


# Save results
results = {
    "model": "EfficientNetB0",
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


# Save final model
best_model.save(MODEL_PATH)


print("\nModel saved:", MODEL_PATH)
print("Results saved:", RESULT_PATH)

print("\nEfficientNetB0 Training Completed Successfully!")

