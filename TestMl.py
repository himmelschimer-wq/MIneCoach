
import numpy as np

# Training data
X = np.array([
    [1],
    [2],
    [3],
    [4],
    [5],
    [6]
], dtype=float)

# Expected outputs
y = np.array([
    20,
    30,
    40,
    50,
    60,
    70
], dtype=float)

# Initialize parameters
weight = np.random.randn()
bias = 0

learning_rate = 0.01
epochs = 1000

# Training
for epoch in range(epochs):

    # Prediction
    prediction = X.flatten() * weight + bias

    # Calculate error
    error = prediction - y

    # Calculate gradients
    dw = np.mean(error * X.flatten()) * 2
    db = np.mean(error) * 2

    # Update parameters
    weight -= learning_rate * dw
    bias -= learning_rate * db

# Final model
print("Weight:", weight)
print("Bias:", bias)

# Make prediction
hours = 7
result = hours * weight + bias

print("Predicted score:", result)
