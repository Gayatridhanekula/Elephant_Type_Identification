
# ResNet50 Implementation
# Elephant Type Identification

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping

# Dataset paths
TRAIN_DIR = r"C:\Users\Gayatri\Downloads\archive\dataset\train"
TEST_DIR = r"C:\Users\Gayatri\Downloads\archive\dataset\test"

# Parameters
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 10

print("Loading Elephant Dataset...")

# Load training dataset with validation split
train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)

# Load testing dataset
test_dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)

# Apply ResNet50 preprocessing
def prepare_dataset(dataset):
    return dataset.map(
        lambda images, labels: (
            preprocess_input(images),
            labels
        )
    ).prefetch(tf.data.AUTOTUNE)

train_dataset = prepare_dataset(train_dataset)
validation_dataset = prepare_dataset(validation_dataset)
test_dataset = prepare_dataset(test_dataset)

# Load pre-trained ResNet50
print("\nLoading ResNet50 Pre-trained Model...")

base_model = ResNet50(
    weights="imagenet",
    include_top=False,
    input_shape=(128, 128, 3)
)

# Freeze pre-trained layers
base_model.trainable = False

# Build ResNet50 classification model
resnet_model = models.Sequential([
    layers.Input(shape=(128, 128, 3)),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(1, activation="sigmoid")
])

# Compile model
resnet_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Display architecture
print("\nRESNET50 MODEL ARCHITECTURE")
resnet_model.summary()

# Early stopping
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

# Train model
print("\nTraining ResNet50 Model...")

history = resnet_model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=EPOCHS,
    callbacks=[early_stopping]
)

# Evaluate model
print("\nEvaluating ResNet50 Model...")

loss, accuracy = resnet_model.evaluate(test_dataset)

# Display results
print("\n========== RESNET50 RESULTS ==========")
print("Test Loss:", round(loss, 4))
print("Test Accuracy:", round(accuracy * 100, 2), "%")

# Save model
resnet_model.save("resnet50_elephant_model.keras")

print("\nResNet50 Model Saved Successfully!")
