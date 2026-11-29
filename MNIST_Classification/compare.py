import matplotlib.pyplot as plt
import numpy as np


# Model accuracy results from training
model_names = ["MLP", "CNN"]
accuracies = [97.95, 99.11]

# Create bar chart
plt.figure(figsize=(9, 6))

bars = plt.bar(
    model_names,
    accuracies,
    width=0.5
)

# Add accuracy labels
for bar, accuracy in zip(bars, accuracies):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.2,
        f"{accuracy:.2f}%",
        ha="center",
        fontsize=12,
        fontweight="bold"
    )

plt.title("MNIST Model Accuracy Comparison", fontsize=15)
plt.xlabel("Deep Learning Models")
plt.ylabel("Test Accuracy (%)")

plt.ylim(90, 101)
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()

# Save graph
plt.savefig("mnist_model_comparison.png", dpi=300)

print("===================================")
print("MNIST MODEL COMPARISON")
print("===================================")
print("MLP Accuracy: 97.95%")
print("CNN Accuracy: 99.11%")
print("Best Model: CNN")
print("Graph saved as mnist_model_comparison.png")

plt.show()
