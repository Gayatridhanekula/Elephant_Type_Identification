
import tensorflow as tf
from pathlib import Path

# Original elephant dataset location
DATASET_ROOT = Path(
    r"C:\Users\Gayatri\Downloads\archive\dataset"
)

TRAIN_DIR = DATASET_ROOT / "train"
TEST_DIR = DATASET_ROOT / "test"

# Image settings
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42

# Load training images
train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    validation_split=0.2,
    subset="training",
    seed=SEED,
    class_names=["African", "Asian"]
)

# Load validation images
val_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    class_names=["African", "Asian"]
)

# Load testing images
test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=["African", "Asian"]
)

# Improve data loading performance
AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

# Display dataset information
print("\n================================")
print("ELEPHANT DATASET LOADED")
print("================================")
print("Training images: 80%")
print("Validation images: 20%")
print("Testing images: Loaded")
print("Image size:", IMAGE_SIZE)
print("Batch size:", BATCH_SIZE)
print("Classes: African and Asian")
print("Class labels: African = 0, Asian = 1")
print("\nDataset loaded successfully!")


