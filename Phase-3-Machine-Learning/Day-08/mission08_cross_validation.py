from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score

# Study hours
X = [[1], [2], [3], [4], [5],
     [6], [7], [8], [9], [10]]

# Exam scores
y = [35, 45, 54, 66, 74, 85, 90, 92, 95, 98]

# Create the model
model = LinearRegression()

# Perform 5-fold cross-validation
scores = cross_val_score(
    model,
    X,
    y,
    cv=5,
    scoring="neg_mean_absolute_error"
)

# Convert negative MAE scores to positive
mae_scores = -scores

print("MAE for each fold:", mae_scores)
print("Average MAE:", mae_scores.mean())