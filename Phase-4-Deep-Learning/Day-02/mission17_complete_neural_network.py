
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# Reproducibility
torch.manual_seed(42)

# 1. Create a synthetic dataset
X = torch.rand(100, 3)

# Features: study hours, previous score, attendance
# All features are normalized between 0 and 1.

y = (
    0.4 * X[:, 0]
    + 0.4 * X[:, 1]
    + 0.2 * X[:, 2]
).unsqueeze(1)

# 2. Split data into training and testing sets
indices = torch.randperm(len(X))

train_indices = indices[:80]
test_indices = indices[80:]

X_train = X[train_indices]
y_train = y[train_indices]

X_test = X[test_indices]
y_test = y[test_indices]

# 3. Create DataLoader
dataset = TensorDataset(X_train, y_train)

train_loader = DataLoader(
    dataset,
    batch_size=16,
    shuffle=True
)

# 4. Build the neural network
class StudentNeuralNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(3, 8),
            nn.ReLU(),
            nn.Linear(8, 4),
            nn.ReLU(),
            nn.Linear(4, 1)
        )

    def forward(self, x):
        return self.network(x)


model = StudentNeuralNetwork()

# 5. Define loss function and optimizer
criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)

# 6. Train the neural network
EPOCHS = 100

print("STUDENT PERFORMANCE NEURAL NETWORK")
print("-----------------------------------")

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0

    for inputs, targets in train_loader:

        # Forward propagation
        predictions = model(inputs)

        # Calculate loss
        loss = criterion(predictions, targets)

        # Clear old gradients
        optimizer.zero_grad()

        # Backpropagation
        loss.backward()

        # Update parameters
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch [{epoch + 1}/{EPOCHS}], "
            f"Loss: {average_loss:.6f}"
        )

# 7. Evaluate the model
model.eval()

with torch.no_grad():

    predictions = model(X_test)

    test_loss = criterion(predictions, y_test)

print("\nMODEL EVALUATION")
print("----------------")
print("Test Loss:", test_loss.item())

# 8. Test a new student
new_student = torch.tensor([[0.8, 0.9, 0.95]])

with torch.no_grad():
    prediction = model(new_student)

print("\nNEW STUDENT PREDICTION")
print("----------------------")
print("Predicted score:", prediction.item() * 100)

# 9. Save the trained model
torch.save(
    model.state_dict(),
    "student_neural_network.pth"
)

print("\nModel saved successfully!")
