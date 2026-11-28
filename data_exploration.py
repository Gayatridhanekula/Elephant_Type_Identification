
# Elephant Type Identification - Data Exploration

import os
from collections import Counter
from PIL import Image
import matplotlib.pyplot as plt

# Dataset location
DATASET_PATH = r"C:\Users\Gayatri\Downloads\archive\dataset"

# Supported image formats
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")

# Store dataset information
class_counts = Counter()
split_counts = Counter()
image_dimensions = Counter()
sample_images = {}

print("=" * 50)
print("ELEPHANT DATASET EXPLORATION")
print("=" * 50)

# Check dataset path
if not os.path.exists(DATASET_PATH):
    print("Dataset folder not found!")
    raise SystemExit

# Explore dataset
for root, dirs, files in os.walk(DATASET_PATH):

    for file in files:

        if file.lower().endswith(IMAGE_EXTENSIONS):

            image_path = os.path.join(root, file)
            folder_parts = [
                part.lower() for part in os.path.relpath(
                    root, DATASET_PATH
                ).split(os.sep)
            ]

            # Identify elephant class
            if any("african" in part for part in folder_parts):
                elephant_type = "African"
            elif any("asian" in part for part in folder_parts):
                elephant_type = "Asian"
            else:
                continue

            class_counts[elephant_type] += 1

            # Identify train/test split
            if "train" in folder_parts:
                split_counts["Train"] += 1
            elif "test" in folder_parts:
                split_counts["Test"] += 1

            # Read image dimensions
            try:
                with Image.open(image_path) as img:
                    image_dimensions[img.size] += 1

                    if elephant_type not in sample_images:
                        sample_images[elephant_type] = image_path

            except Exception:
                print("Unable to read:", image_path)

# Display dataset summary
total_images = sum(class_counts.values())

print("\n1. DATASET SUMMARY")
print("-" * 30)
print("African Elephant:", class_counts["African"])
print("Asian Elephant:", class_counts["Asian"])
print("Total Images:", total_images)

print("\n2. DATA SPLIT")
print("-" * 30)
print("Training Images:", split_counts["Train"])
print("Testing Images:", split_counts["Test"])

print("\n3. IMAGE DIMENSIONS")
print("-" * 30)

for dimension, count in image_dimensions.most_common(5):
    print(dimension, ":", count, "images")

# Plot class distribution
plt.figure(figsize=(7, 5))

plt.bar(
    ["African Elephant", "Asian Elephant"],
    [class_counts["African"], class_counts["Asian"]]
)

plt.title("Elephant Dataset Class Distribution")
plt.xlabel("Elephant Types")
plt.ylabel("Number of Images")
plt.tight_layout()
plt.savefig("class_distribution.png")
plt.show()

# Display sample elephant images
fig, axes = plt.subplots(1, 2, figsize=(10, 5))

for ax, elephant_type in zip(axes, ["African", "Asian"]):

    if elephant_type in sample_images:
        img = Image.open(sample_images[elephant_type])
        ax.imshow(img)
        ax.set_title(elephant_type + " Elephant")
    else:
        ax.set_title(elephant_type + " Image Not Found")

    ax.axis("off")

plt.tight_layout()
plt.savefig("sample_elephant_images.png")
plt.show()

print("\nData exploration completed successfully!")
