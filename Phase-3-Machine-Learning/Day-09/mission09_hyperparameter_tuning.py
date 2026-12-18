from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_absolute_error

# Study hours
X = [[1], [2], [3], [4], [5],
     [6], [7], [8], [9], [10]]

# Exam scores
y = [35, 45, 54, 66, 74, 85, 90, 92, 95, 98]

# Keep some data for final testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create a model
model = DecisionTreeRegressor(random_state=42)

# Settings we want to try
parameter_grid = {
    "max_depth": [1, 2, 3, None],
    "min_samples_split": [2, 3, 4]
}

# Search for the best settings
grid_search = GridSearchCV(
    estimator=model,
    param_grid=parameter_grid,
    cv=3,
    scoring="neg_mean_absolute_error"
)

# Train and evaluate combinations
grid_search.fit(X_train, y_train)

# Best hyperparameters
print("Best parameters:")
print(grid_search.best_params_)

# Best average validation MAE
best_cv_mae = -grid_search.best_score_
print("Best CV MAE:", best_cv_mae)

# Evaluate the selected model on the test data
best_model = grid_search.best_estimator_

test_predictions = best_model.predict(X_test)

test_mae = mean_absolute_error(
    y_test,
    test_predictions
)

print("Test MAE:", test_mae)