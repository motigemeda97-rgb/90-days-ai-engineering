
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Create our student dataset
data = {
    "study_hours": [2, 3, 4, 5, 6, 7, 8, 2, 5, 9, 4, 6],
    "attendance": [60, 65, 75, 80, 90, 95, 98, 55, 85, 95, 70, 88],
    "previous_score": [50, 55, 60, 65, 75, 80, 90, 45, 70, 95, 60, 78],
    "department": [
        "CS", "IT", "SE", "CS", "SE", "IT",
        "CS", "IT", "SE", "CS", "IT", "SE"
    ],
    "final_score": [48, 55, 65, 68, 80, 85, 95, 42, 75, 98, 60, 82]
}

df = pd.DataFrame(data)

# 2. Feature engineering
df["study_efficiency"] = (
    df["study_hours"] * df["attendance"] / 100
)

# 3. Separate features and target
X = df.drop("final_score", axis=1)
y = df["final_score"]

# 4. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# 5. Identify column types
numeric_features = [
    "study_hours",
    "attendance",
    "previous_score",
    "study_efficiency"
]

categorical_features = ["department"]

# 6. Numerical preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 7. Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# 8. Combine preprocessing
preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

# 9. Build complete ML pipeline
model = Pipeline([
    ("preprocessing", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])

# 10. Train the model
model.fit(X_train, y_train)

# 11. Make predictions
predictions = model.predict(X_test)

# 12. Evaluate
print("Actual scores:", y_test.tolist())
print("Predictions:", predictions.round(2).tolist())

print("MAE:", mean_absolute_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))
