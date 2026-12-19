# Day 2: Neural Networks with PyTorch

## Overview
This mission introduces neural networks and their training process using PyTorch.

## Learning Objectives
- Understand neural network architecture.
- Build networks using nn.Module and nn.Sequential.
- Understand activation functions.
- Learn common loss functions.
- Understand optimizers and gradient descent.
- Train and evaluate a simple neural network.

## Concepts Covered

### 1. Neural Network Architecture
- Input layer
- Hidden layers
- Output layer
- nn.Linear()
- nn.Sequential()

### 2. Activation Functions
- ReLU
- Sigmoid
- Tanh

### 3. Loss Functions
- Mean Squared Error (MSE)
- Mean Absolute Error (L1)
- Cross Entropy

### 4. Optimizers
- SGD
- Adam
- RMSprop
- zero_grad()
- backward()
- step()

## Mission Files

| File | Description |
|---|---|
| mission17_neural_network.py | Basic neural network |
| mission17_activation_functions.py | Activation functions |
| mission17_loss_functions.py | Loss functions |
| mission17_optimizers.py | Optimizers and training |
| mission17_complete_neural_network.py | Complete student performance prediction project |

## How to Run

Run each script from this directory:

    py mission17_neural_network.py
    py mission17_activation_functions.py
    py mission17_loss_functions.py
    py mission17_optimizers.py
    py mission17_complete_neural_network.py

## Training Process
1. Make predictions.
2. Calculate the loss.
3. Clear previous gradients using zero_grad().
4. Calculate gradients using backward().
5. Update model parameters using optimizer.step().

## Final Project
A student performance prediction neural network built with PyTorch.

The project uses synthetic data, splits it into training and testing sets, trains a neural network, evaluates it, makes a new prediction, and saves the model.

## Key Takeaway
Neural networks learn by adjusting their parameters to reduce prediction errors during training.
