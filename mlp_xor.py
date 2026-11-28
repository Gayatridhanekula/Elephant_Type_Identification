
# Multi-Layer Perceptron (MLP) XOR Gate

import numpy as np

# Sigmoid activation function
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# Input data
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

# XOR target output
Y = np.array([
    [0],
    [1],
    [1],
    [0]
])

# Initialize weights and biases
np.random.seed(42)

W1 = np.random.randn(2, 2)
b1 = np.zeros((1, 2))

W2 = np.random.randn(2, 1)
b2 = np.zeros((1, 1))

# Learning rate
learning_rate = 0.5

# Training
for epoch in range(10000):

    # Forward propagation
    hidden_input = np.dot(X, W1) + b1
    hidden_output = sigmoid(hidden_input)

    final_input = np.dot(hidden_output, W2) + b2
    predicted_output = sigmoid(final_input)

    # Backpropagation
    output_error = predicted_output - Y

    d_output = output_error * predicted_output * (1 - predicted_output)

    hidden_error = np.dot(d_output, W2.T)
    d_hidden = hidden_error * hidden_output * (1 - hidden_output)

    # Update weights and biases
    W2 -= learning_rate * np.dot(hidden_output.T, d_output)
    b2 -= learning_rate * np.sum(d_output, axis=0, keepdims=True)

    W1 -= learning_rate * np.dot(X.T, d_hidden)
    b1 -= learning_rate * np.sum(d_hidden, axis=0, keepdims=True)


# Display results
print("MLP XOR GATE")
print("-------------------------")
print("X1  X2  Actual  Predicted")

for i in range(len(X)):
    prediction = 1 if predicted_output[i][0] >= 0.5 else 0

    print(
        f"{X[i][0]}   {X[i][1]}     "
        f"{Y[i][0]}        {prediction}"
    )
