
import torch
import torch.nn as nn

# Input values
x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])

# Activation functions
relu = nn.ReLU()
sigmoid = nn.Sigmoid()
tanh = nn.Tanh()

# Apply activation functions
print("INPUT:")
print(x)

print("\nRELU:")
print(relu(x))

print("\nSIGMOID:")
print(sigmoid(x))

print("\nTANH:")
print(tanh(x))
