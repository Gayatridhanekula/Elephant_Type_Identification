import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import MLP, CNN


# Configuration
SEED = 42
BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 0.001

DATA_DIR = "data"
MODEL_DIR = "models"

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# Set random seeds
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# Select device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("===================================")
print("MNIST CLASSIFICATION")
print("===================================")
print("Device:", device)
print("Batch size:", BATCH_SIZE)
print("Epochs:", EPOCHS)
print("Learning rate:", LEARNING_RATE)


# Normalize images
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])


# Load MNIST dataset
print("\nDownloading/loading MNIST dataset...")

train_dataset = datasets.MNIST(
    root=DATA_DIR,
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.MNIST(
    root=DATA_DIR,
    train=False,
    download=True,
    transform=transform
)


# Create mini-batches
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Training images:", len(train_dataset))
print("Testing images:", len(test_dataset))


# Training and evaluation function
def train_model(model, model_name):

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print("\n===================================")
    print("TRAINING", model_name)
    print("===================================")

    for epoch in range(EPOCHS):

        model.train()
        running_loss = 0.0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        average_loss = running_loss / len(train_loader)

        # Evaluate model
        model.eval()

        correct = 0
        total = 0

        with torch.no_grad():

            for images, labels in test_loader:

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                _, predicted = torch.max(outputs, 1)

                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = 100 * correct / total

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Loss: {average_loss:.4f} "
            f"Test Accuracy: {accuracy:.2f}%"
        )

    # Save model weights
    save_path = os.path.join(
        MODEL_DIR,
        model_name.lower() + "_mnist.pt"
    )

    torch.save(model.state_dict(), save_path)

    print("\nModel saved:", save_path)
    print("Final Test Accuracy:", f"{accuracy:.2f}%")

    return accuracy


# Train MLP
mlp_model = MLP()
mlp_accuracy = train_model(mlp_model, "MLP")


# Train CNN
cnn_model = CNN()
cnn_accuracy = train_model(cnn_model, "CNN")


# Compare both models
print("\n===================================")
print("FINAL MODEL COMPARISON")
print("===================================")
print(f"MLP Accuracy: {mlp_accuracy:.2f}%")
print(f"CNN Accuracy: {cnn_accuracy:.2f}%")
print("Training completed successfully!")
