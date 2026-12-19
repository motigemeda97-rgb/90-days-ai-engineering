
import torch
import torch.nn as nn

# Build our first neural network
model = nn.Sequential(
    nn.Linear(2, 4),
    nn.ReLU(),
    nn.Linear(4, 1)
)

# Create sample input data
X = torch.tensor([
    [1.0, 2.0],
    [3.0, 4.0],
    [5.0, 6.0]
])

# Make predictions
predictions = model(X)

# Display results
print("NEURAL NETWORK MISSION 17")
print("-------------------------")

print("Input data:")
print(X)

print("\nModel architecture:")
print(model)

print("\nPredictions:")
print(predictions)

print("\nPrediction shape:")
print(predictions.shape)
