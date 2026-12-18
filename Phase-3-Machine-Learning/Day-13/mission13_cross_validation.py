
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score

# 1. Load dataset
iris = load_iris()

X = iris.data
y = iris.target

# 2. Create model
model = DecisionTreeClassifier(random_state=42)

# 3. Perform 5-fold cross-validation
scores = cross_val_score(
    model,
    X,
    y,
    cv=5,
    scoring="accuracy"
)

# 4. Display results
print("Individual Fold Scores:", scores)

print("Average Accuracy:", scores.mean())

print("Standard Deviation:", scores.std())
