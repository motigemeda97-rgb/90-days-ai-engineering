
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Study hours and attendance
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

# Create SVM pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="linear"))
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
