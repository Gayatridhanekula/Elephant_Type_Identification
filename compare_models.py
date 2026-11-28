
import json
import os
import matplotlib.pyplot as plt

print("\n====================================")
print("ANN vs CNN MODEL COMPARISON")
print("====================================")

# Load ANN results
with open("results/ann_results.json", "r") as file:
    ann_results = json.load(file)

# Load CNN results
with open("results/cnn_results.json", "r") as file:
    cnn_results = json.load(file)

# Extract accuracy and loss
ann_accuracy = ann_results["test_accuracy"] * 100
cnn_accuracy = cnn_results["test_accuracy"] * 100

ann_loss = ann_results["test_loss"]
cnn_loss = cnn_results["test_loss"]

# Display comparison
print("\nMODEL PERFORMANCE")
print("------------------------------------")

print(f"ANN Accuracy : {ann_accuracy:.2f}%")
print(f"CNN Accuracy : {cnn_accuracy:.2f}%")

print(f"ANN Loss     : {ann_loss:.4f}")
print(f"CNN Loss     : {cnn_loss:.4f}")

# Identify better model
if cnn_accuracy > ann_accuracy:
    better_model = "CNN"
elif ann_accuracy > cnn_accuracy:
    better_model = "ANN"
else:
    better_model = "Both models have equal accuracy"

print("\nBETTER PERFORMING MODEL:", better_model)

# Create results folder
os.makedirs("results", exist_ok=True)

# Plot accuracy comparison
plt.figure(figsize=(8, 5))

models = ["ANN", "CNN"]
accuracies = [ann_accuracy, cnn_accuracy]

bars = plt.bar(models, accuracies)

plt.title("ANN vs CNN Accuracy Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Test Accuracy (%)")
plt.ylim(0, 100)

for bar, accuracy in zip(bars, accuracies):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{accuracy:.2f}%",
        ha="center"
    )

plt.tight_layout()
plt.savefig("results/accuracy_comparison.png")
plt.show()

# Plot loss comparison
plt.figure(figsize=(8, 5))

losses = [ann_loss, cnn_loss]

bars = plt.bar(models, losses)

plt.title("ANN vs CNN Loss Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Test Loss")

for bar, loss in zip(bars, losses):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{loss:.4f}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.savefig("results/loss_comparison.png")
plt.show()

print("\nComparison charts saved successfully!")
print("Results folder: results/")
print("\nModel comparison completed successfully!")
