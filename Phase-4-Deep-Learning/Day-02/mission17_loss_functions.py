
import torch
import torch.nn as nn

# Actual values
actual = torch.tensor([90.0, 80.0, 70.0])

# Model predictions
predicted = torch.tensor([85.0, 75.0, 65.0])

# 1. Mean Squared Error
mse = nn.MSELoss()
mse_loss = mse(predicted, actual)

# 2. Mean Absolute Error
mae = nn.L1Loss()
mae_loss = mae(predicted, actual)

print("LOSS FUNCTION MISSION")
print("---------------------")

print("Actual values:", actual)
print("Predictions:", predicted)

print("\nMean Squared Error:", mse_loss.item())
print("Mean Absolute Error:", mae_loss.item())


# Classification example

criterion = nn.CrossEntropyLoss()

# Raw model outputs (logits)
outputs = torch.tensor([
    [2.0, 1.0, 0.1],
    [0.5, 2.5, 1.0]
])

# Correct class labels
labels = torch.tensor([0, 1])

# Calculate classification loss
classification_loss = criterion(outputs, labels)

print("\nCross Entropy Loss:")
print(classification_loss.item())