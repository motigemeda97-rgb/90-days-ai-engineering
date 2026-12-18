# Day 01 — PyTorch Fundamentals and Tensors

## Overview

This lesson introduces PyTorch and its fundamental data structure: tensors.

The goal was to understand how to create, inspect, manipulate, and perform mathematical operations on tensors.

## Learning Objectives

By the end of this lesson, I learned how to:

- Import and use the PyTorch library.
- Create scalar, vector, and matrix tensors.
- Understand tensor dimensions (`ndim`) and shapes (`shape`).
- Generate tensors using different PyTorch functions.
- Perform mathematical operations on tensors.
- Perform matrix multiplication.
- Reshape tensors.
- Access tensor elements using indexing and slicing.
- Understand tensor data types (`dtype`).
- Identify the device on which a tensor is stored.

## Key Concepts

### 1. Importing PyTorch

```python
import torch
```

### 2. Creating Tensors

```python
scalar = torch.tensor(5)
vector = torch.tensor([1, 2, 3])
matrix = torch.tensor([[1, 2], [3, 4]])
```

### 3. Generating Tensors

```python
torch.zeros(3, 3)
torch.ones(2, 3)
torch.rand(2, 3)
torch.arange(0, 10)
```

### 4. Tensor Properties

```python
tensor.ndim
tensor.shape
tensor.dtype
tensor.device
```

### 5. Tensor Operations

```python
a + b
a - b
a * b
a / b

torch.matmul(a, b)
```

### 6. Reshaping

```python
numbers = torch.arange(1, 7)
matrix = numbers.reshape(2, 3)
```

### 7. Indexing and Slicing

```python
matrix[0]
matrix[1, 2]
matrix[:, 1]
```

## Practical Project

**Project:** PyTorch Tensor Explorer

Created a Python program that demonstrates:

- Tensor creation and inspection.
- Tensor dimensions and shapes.
- Data types and devices.
- Mathematical operations.
- Matrix reshaping.
- Indexing and slicing.

## Environment

- Language: Python
- Library: PyTorch
- IDE: Visual Studio Code
- Operating System: Windows 11
- PyTorch installation: CPU version

## Learning Outcome

I now understand the fundamentals of PyTorch tensors and can create, inspect, reshape, and manipulate tensors using Python.

**Status: Completed**