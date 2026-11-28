
# Perceptron AND Gate

def activation_function(value):
    return 1 if value >= 0 else 0


def perceptron_and(x1, x2):
    # Initialize weights and bias
    w1 = 1
    w2 = 1
    bias = -1.5

    # Calculate weighted sum
    net_input = (x1 * w1) + (x2 * w2) + bias

    # Apply activation function
    output = activation_function(net_input)

    return output


print("PERCEPTRON AND GATE")
print("-------------------")
print("X1  X2  Output")

inputs = [(0, 0), (0, 1), (1, 0), (1, 1)]

for x1, x2 in inputs:
    result = perceptron_and(x1, x2)
    print(f"{x1}   {x2}     {result}")
