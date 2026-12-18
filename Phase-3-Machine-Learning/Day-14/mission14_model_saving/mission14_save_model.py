
import joblib
from sklearn.linear_model import LinearRegression

# Training data
X = [[1], [2], [3], [4], [5], [6]]
y = [35, 45, 55, 65, 75, 85]

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Save trained model
joblib.dump(model, "student_model.pkl")

print("Model saved successfully!")

# Load saved model
loaded_model = joblib.load("student_model.pkl")

# Make prediction
prediction = loaded_model.predict([[7]])

print("Predicted score:", prediction[0])
