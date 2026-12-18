
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Features: study hours and attendance
X = [
    [1, 40],
    [2, 45],
    [3, 50],
    [4, 55],
    [5, 70],
    [6, 75],
    [7, 85],
    [8, 90]
]

# 0 = Fail, 1 = Pass
y = [0, 0, 0, 0, 1, 1, 1, 1]

# Create pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=3))
])

# Train
model.fit(X, y)

# Predict
prediction = model.predict([[5, 68]])

print("Prediction:", prediction[0])

if prediction[0] == 1:
    print("Student will PASS")
else:
    print("Student will FAIL")
