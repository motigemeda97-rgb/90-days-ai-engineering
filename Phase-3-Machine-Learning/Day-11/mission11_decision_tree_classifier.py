
from sklearn.tree import DecisionTreeClassifier

# Training data
X = [[1], [2], [3], [4], [5], [6], [7], [8]]
y = [0, 0, 0, 1, 1, 1, 1, 1]

# Create model
model = DecisionTreeClassifier(random_state=42)

# Train
model.fit(X, y)

# Predict
prediction = model.predict([[4.5]])

print("Prediction:", prediction[0])

if prediction[0] == 1:
    print("Student will PASS")
else:
    print("Student will FAIL")
