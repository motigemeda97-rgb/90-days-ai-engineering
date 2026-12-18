import torch

# 0D Tensor - Scalar
scalar = torch.tensor(5)

# 1D Tensor - Vector
vector = torch.tensor([1, 2, 3])

# 2D Tensor - Matrix
matrix = torch.tensor([
    [1, 2],
    [3, 4]
])

print("Scalar:", scalar)
print("Vector:", vector)
print("Matrix:")
print(matrix)
print("\n--- Tensor Dimensions ---")

print("Scalar dimensions:", scalar.ndim)
print("Vector dimensions:", vector.ndim)
print("Matrix dimensions:", matrix.ndim)

print("\n--- Tensor Shapes ---")

print("Scalar shape:", scalar.shape)
print("Vector shape:", vector.shape)
print("Matrix shape:", matrix.shape)

print("\n--- Creating Tensors ---")

# Tensor filled with zeros
zeros = torch.zeros(3, 3)
print("Zeros:")
print(zeros)

# Tensor filled with ones
ones = torch.ones(2, 3)
print("Ones:")
print(ones)

# Random tensor
random_tensor = torch.rand(2, 3)
print("Random Tensor:")
print(random_tensor)

# Sequence of numbers
sequence = torch.arange(0, 10)
print("Sequence:")
print(sequence)

print("\n--- Tensor Operations ---")

a = torch.tensor([10, 20, 30])
b = torch.tensor([1, 2, 3])

print("Addition:", a + b)
print("Subtraction:", a - b)
print("Multiplication:", a * b)
print("Division:", a / b)

print("\n--- Matrix Multiplication ---")

x = torch.tensor([[1, 2],
                  [3, 4]])

y = torch.tensor([[5, 6],
                  [7, 8]])

result = torch.matmul(x, y)

print("Matrix multiplication:")
print(result)

print("\n--- Tensor Reshaping ---")

numbers = torch.arange(1, 7)

print("Original tensor:", numbers)
print("Original shape:", numbers.shape)

matrix = numbers.reshape(2, 3)

print("\nReshaped tensor:")
print(matrix)
print("New shape:", matrix.shape)

another_matrix = numbers.reshape(3, 2)

print("\nAnother reshaped tensor:")
print(another_matrix)
print("New shape:", another_matrix.shape)

print("\n--- Tensor Indexing and Slicing ---")

numbers = torch.tensor([10, 20, 30, 40, 50])

print("First element:", numbers[0])
print("Third element:", numbers[2])
print("Last element:", numbers[-1])

print("Slicing:", numbers[1:4])

matrix = torch.tensor([
    [10, 20, 30],
    [40, 50, 60],
    [70, 80, 90]
])

print("\nFirst row:", matrix[0])
print("Element at row 1, column 2:", matrix[1, 2])
print("Second column:", matrix[:, 1])

integer_tensor = torch.tensor([1, 2, 3])
float_tensor = torch.tensor([1.5, 2.5, 3.5])

print(integer_tensor.dtype)
print(float_tensor.dtype)


print("\n--- Tensor Devices ---")

tensor = torch.tensor([1, 2, 3])

print("Tensor device:", tensor.device)

cpu_tensor = tensor.to("cpu")

print("CPU tensor:", cpu_tensor)
print("CPU device:", cpu_tensor.device)



print("\n========== PYTORCH TENSOR EXPLORER ==========")

# Create a tensor
data = torch.tensor([
    [10, 20, 30],
    [40, 50, 60],
    [70, 80, 90]
])

# Display tensor
print("\nOriginal Tensor:")
print(data)

# Display dimensions
print("\nDimensions:", data.ndim)

# Display shape
print("Shape:", data.shape)

# Display data type
print("Data Type:", data.dtype)

# Display device
print("Device:", data.device)

# Mathematical operations
print("\nAddition:")
print(data + 10)

print("\nMultiplication:")
print(data * 2)

# Reshape
print("\nReshaped Tensor:")
print(data.reshape(1, 9))

# Indexing
print("\nFirst Row:")
print(data[0])

# Slicing
print("\nSecond Column:")
print(data[:, 1])

print("\n========== MISSION COMPLETED ==========")