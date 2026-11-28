
import numpy as np

# Perceptron implementation
class Perceptron:

    def __init__(self, learning_rate=0.1, epochs=10):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = 0

    def activation(self, value):
        return 1 if value >= 0 else 0

    def train(self, X, y):
        self.weights = np.zeros(X.shape[1])

        for epoch in range(self.epochs):
            for inputs, target in zip(X, y):
                prediction = self.activation(
                    np.dot(inputs, self.weights) + self.bias
                )

                error = target - prediction

                self.weights += self.learning_rate * error * inputs
                self.bias += self.learning_rate * error

    def predict(self, X):
        return np.array([
            self.activation(np.dot(inputs, self.weights) + self.bias)
            for inputs in X
        ])


# AND gate demonstration
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([0, 0, 0, 1])

model = Perceptron()
model.train(X, y)

predictions = model.predict(X)

print("PERCEPTRON - AND GATE")
print("---------------------")

for inputs, prediction in zip(X, predictions):
    print(f"Input: {inputs} | Prediction: {prediction}")

print("\nTraining completed successfully!")
print("Weights:", model.weights)
print("Bias:", model.bias)
