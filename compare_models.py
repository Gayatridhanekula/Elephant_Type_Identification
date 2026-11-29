
import json
import os
import matplotlib.pyplot as plt

print("\n==============================================")
print("ELEPHANT TYPE IDENTIFICATION - MODEL COMPARISON")
print("==============================================")

# Create results folder
os.makedirs("results", exist_ok=True)

# Model result files
result_files = {
    "ANN": "results/ann_results.json",
    "CNN": "results/cnn_results.json",
    "ResNet50": "resnet50_results.json",
    "EfficientNetB0": "efficientnet_results.json",
    "Custom ConvNet": "convnet_results.json"
}

# Load available model results
model_results = {}

for model_name, file_path in result_files.items():

    if os.path.exists(file_path):
        with open(file_path, "r") as file:
            model_results[model_name] = json.load(file)

        print(f"{model_name} results loaded successfully.")

    else:
        print(f"WARNING: {file_path} not found. Skipping {model_name}.")

if len(model_results) < 2:
    raise ValueError("At least two model result files are required.")

# Extract performance metrics
models = []
accuracies = []
losses = []
training_times = []

for model_name, results in model_results.items():

    models.append(model_name)

    accuracy = results["test_accuracy"] * 100
    loss = results["test_loss"]
    training_time = results.get("training_time_seconds", 0)

    accuracies.append(accuracy)
    losses.append(loss)
    training_times.append(training_time)


# Display comparison
print("\n========== MODEL PERFORMANCE ==========")

for i, model_name in enumerate(models):

    print(f"\nModel: {model_name}")
    print(f"Accuracy: {accuracies[i]:.2f}%")
    print(f"Loss: {losses[i]:.4f}")
    print(f"Training Time: {training_times[i]:.2f} seconds")


# Identify best performing model
best_index = accuracies.index(max(accuracies))
best_model = models[best_index]

print("\n==============================================")
print("BEST PERFORMING MODEL:", best_model)
print(f"Highest Test Accuracy: {accuracies[best_index]:.2f}%")
print("==============================================")


# Accuracy comparison graph
plt.figure(figsize=(11, 6))

bars = plt.bar(models, accuracies)

plt.title("Accuracy Comparison of Deep Learning Models")
plt.xlabel("Deep Learning Models")
plt.ylabel("Test Accuracy (%)")
plt.ylim(0, 100)
plt.xticks(rotation=20)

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


# Loss comparison graph
plt.figure(figsize=(11, 6))

bars = plt.bar(models, losses)

plt.title("Loss Comparison of Deep Learning Models")
plt.xlabel("Deep Learning Models")
plt.ylabel("Test Loss")
plt.xticks(rotation=20)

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


# Training time comparison graph
plt.figure(figsize=(11, 6))

bars = plt.bar(models, training_times)

plt.title("Training Time Comparison of Deep Learning Models")
plt.xlabel("Deep Learning Models")
plt.ylabel("Training Time (Seconds)")
plt.xticks(rotation=20)

for bar, training_time in zip(bars, training_times):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{training_time:.2f}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.savefig("results/training_time_comparison.png")
plt.show()


# Save comparison results
comparison_results = {}

for i, model_name in enumerate(models):
    comparison_results[model_name] = {
        "accuracy": accuracies[i],
        "loss": losses[i],
        "training_time_seconds": training_times[i]
    }

with open("results/model_comparison.json", "w") as file:
    json.dump(comparison_results, file, indent=4)


print("\n==============================================")
print("COMPARISON COMPLETED SUCCESSFULLY!")
print("==============================================")
print("Generated files:")
print("1. results/accuracy_comparison.png")
print("2. results/loss_comparison.png")
print("3. results/training_time_comparison.png")
print("4. results/model_comparison.json")

