
from sklearn.linear_model import LogisticRegression

# Training data
X = [[1], [2], [3], [4], [5], [6], [7], [8]]
y = [0, 0, 0, 1, 1, 1, 1, 1]

# Create model
model = LogisticRegression()

# Train model
model.fit(X, y)

# Predict a new student
prediction = model.predict([[4.5]])
probability = model.predict_proba([[4.5]])

print("Prediction:", prediction[0])
print("Probability:", probability)

if prediction[0] == 1:
    print("Student will PASS")
else:
    print("Student will FAIL")
