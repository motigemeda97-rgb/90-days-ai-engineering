from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

# Study hours
X = [[1], [2], [3], [4], [5], [6], [7], [8], [9], [10]]

# Exam scores
y = [35, 45, 54, 66, 74, 85, 90, 92, 95, 98]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# A very simple model
simple_model = DecisionTreeRegressor(max_depth=1)

simple_model.fit(X_train, y_train)

simple_train_predictions = simple_model.predict(X_train)
simple_test_predictions = simple_model.predict(X_test)

print("Simple model")
print(
    "Training MAE:",
    mean_absolute_error(y_train, simple_train_predictions)
)
print(
    "Testing MAE:",
    mean_absolute_error(y_test, simple_test_predictions)
)

# A very complex model
complex_model = DecisionTreeRegressor()

complex_model.fit(X_train, y_train)

complex_train_predictions = complex_model.predict(X_train)
complex_test_predictions = complex_model.predict(X_test)

print("\nComplex model")
print(
    "Training MAE:",
    mean_absolute_error(y_train, complex_train_predictions)
)
print(
    "Testing MAE:",
    mean_absolute_error(y_test, complex_test_predictions)
)