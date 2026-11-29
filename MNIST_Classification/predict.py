import torch
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from model import MLP, CNN


# Configuration
DATA_DIR = "data"
MODEL_DIR = "models"
IMAGE_COUNT = 10

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Image transformation
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])


# Load MNIST test dataset
test_dataset = datasets.MNIST(
    root=DATA_DIR,
    train=False,
    download=True,
    transform=transform
)


# Load trained MLP
mlp_model = MLP().to(device)

mlp_model.load_state_dict(
    torch.load(
        f"{MODEL_DIR}/mlp_mnist.pt",
        map_location=device,
        weights_only=True
    )
)


# Load trained CNN
cnn_model = CNN().to(device)

cnn_model.load_state_dict(
    torch.load(
        f"{MODEL_DIR}/cnn_mnist.pt",
        map_location=device,
        weights_only=True
    )
)


mlp_model.eval()
cnn_model.eval()

print("===================================")
print("MNIST DIGIT PREDICTION")
print("===================================")
print("Both trained models loaded successfully!")


# Create visualization
fig, axes = plt.subplots(2, 5, figsize=(14, 7))

correct_mlp = 0
correct_cnn = 0


# Predict 10 handwritten digits
for index in range(IMAGE_COUNT):

    image, actual_label = test_dataset[index]

    input_image = image.unsqueeze(0).to(device)

    with torch.no_grad():

        mlp_output = mlp_model(input_image)
        cnn_output = cnn_model(input_image)

        mlp_prediction = mlp_output.argmax(dim=1).item()
        cnn_prediction = cnn_output.argmax(dim=1).item()

    if mlp_prediction == actual_label:
        correct_mlp += 1

    if cnn_prediction == actual_label:
        correct_cnn += 1

    ax = axes[index // 5][index % 5]

    ax.imshow(image.squeeze().numpy(), cmap="gray")

    ax.set_title(
        f"Actual: {actual_label}\n"
        f"MLP: {mlp_prediction} | CNN: {cnn_prediction}"
    )

    ax.axis("off")

    print(
        f"Image {index + 1}: Actual={actual_label}, "
        f"MLP={mlp_prediction}, CNN={cnn_prediction}"
    )


# Calculate selected-image accuracy
mlp_accuracy = correct_mlp / IMAGE_COUNT * 100
cnn_accuracy = correct_cnn / IMAGE_COUNT * 100

print("\n===================================")
print("PREDICTION COMPARISON")
print("===================================")
print(f"MLP Accuracy: {mlp_accuracy:.2f}%")
print(f"CNN Accuracy: {cnn_accuracy:.2f}%")


plt.suptitle(
    "MNIST Handwritten Digit Prediction: MLP vs CNN",
    fontsize=15
)

plt.tight_layout()
plt.show()
