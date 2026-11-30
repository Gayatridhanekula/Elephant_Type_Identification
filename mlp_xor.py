
import numpy as np
from sklearn.neural_network import MLPClassifier

# XOR input data
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

# Expected XOR output
y = np.array([0, 1, 1, 0])

# Create Multilayer Perceptron
model = MLPClassifier(
    hidden_layer_sizes=(8, 8),
    activation="tanh",
    solver="lbfgs",
    max_iter=5000,
    random_state=42
)

# Train the model
model.fit(X, y)

# Predict output
predictions = model.predict(X)

# Display results
print("MLP XOR GATE")
print("-------------------------")
print("X1  X2  Actual  Predicted")

for i in range(len(X)):
    print(
        X[i][0],
        X[i][1],
        "   ",
        y[i],
        "       ",
        predictions[i]
    )

accuracy = np.mean(predictions == y) * 100
print(f"\nAccuracy: {accuracy:.2f}%")

