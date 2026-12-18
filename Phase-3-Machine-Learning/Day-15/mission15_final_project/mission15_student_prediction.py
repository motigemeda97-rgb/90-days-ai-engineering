
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    cross_val_score
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# ==========================================
# 1. CREATE STUDENT DATASET
# ==========================================

print("\n========== STUDENT PERFORMANCE AI ==========")

rng = np.random.default_rng(42)

n = 500

study_hours = rng.uniform(1, 10, n)
attendance = rng.uniform(40, 100, n)
previous_score = rng.uniform(30, 100, n)
assignment_score = rng.uniform(30, 100, n)
completed_assignments = rng.integers(1, 11, n)

program = rng.choice(
    ["Software Engineering", "Computer Science", "IT"],
    n
)

# Generate target scores for this educational simulation
scores = (
    0.25 * study_hours * 10
    + 0.20 * attendance
    + 0.30 * previous_score
    + 0.15 * assignment_score
    + 0.10 * completed_assignments * 10
    + rng.normal(0, 5, n)
)

scores = np.clip(scores, 0, 100)

data = pd.DataFrame({
    "study_hours": study_hours,
    "attendance": attendance,
    "previous_score": previous_score,
    "assignment_score": assignment_score,
    "completed_assignments": completed_assignments,
    "program": program,
    "final_score": scores
})

# Introduce missing values for preprocessing practice
data.loc[rng.choice(n, 20, replace=False), "previous_score"] = np.nan
data.loc[rng.choice(n, 15, replace=False), "assignment_score"] = np.nan

print("\nDataset created successfully!")
print("Dataset shape:", data.shape)
print("\nFirst five records:")
print(data.head())

print("\nMissing values:")
print(data.isnull().sum())


# ==========================================
# 2. FEATURE ENGINEERING
# ==========================================

data["study_attendance_interaction"] = (
    data["study_hours"] * data["attendance"] / 100
)

print("\nFeature engineering completed!")


# ==========================================
# 3. SEPARATE FEATURES AND TARGET
# ==========================================

X = data.drop("final_score", axis=1)
y = data["final_score"]

numeric_features = [
    "study_hours",
    "attendance",
    "previous_score",
    "assignment_score",
    "completed_assignments",
    "study_attendance_interaction"
]

categorical_features = ["program"]


# ==========================================
# 4. SPLIT DATA
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# 5. PREPROCESSING
# ==========================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])


# ==========================================
# 6. CREATE COMPLETE ML PIPELINE
# ==========================================

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(random_state=42))
])


# ==========================================
# 7. HYPERPARAMETER TUNING
# ==========================================

param_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [None, 10],
    "model__min_samples_split": [2, 5]
}

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="neg_mean_absolute_error",
    n_jobs=-1
)

print("\nTraining and tuning model...")

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_

print("\nBest parameters:")
print(grid_search.best_params_)


# ==========================================
# 8. CROSS-VALIDATION
# ==========================================

cv_scores = cross_val_score(
    best_model,
    X_train,
    y_train,
    cv=5,
    scoring="neg_mean_absolute_error"
)

cv_mae = -cv_scores

print("\nCross-validation MAE scores:")
print(cv_mae)

print("Average CV MAE:", cv_mae.mean())


# ==========================================
# 9. MODEL EVALUATION
# ==========================================

predictions = best_model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\n========== MODEL EVALUATION ==========")

print("Test MAE:", mae)
print("Test R2 Score:", r2)


# ==========================================
# 10. SAVE COMPLETE PIPELINE
# ==========================================

joblib.dump(
    best_model,
    "student_performance_pipeline.joblib"
)

print("\nComplete ML pipeline saved successfully!")


# ==========================================
# 11. LOAD SAVED PIPELINE
# ==========================================

loaded_model = joblib.load(
    "student_performance_pipeline.joblib"
)

print("Saved pipeline loaded successfully!")


# ==========================================
# 12. PREDICT A NEW STUDENT
# ==========================================

new_student = pd.DataFrame({
    "study_hours": [7],
    "attendance": [90],
    "previous_score": [75],
    "assignment_score": [80],
    "completed_assignments": [9],
    "program": ["Software Engineering"]
})

# Apply the same feature engineering
new_student["study_attendance_interaction"] = (
    new_student["study_hours"] * new_student["attendance"] / 100
)

new_prediction = loaded_model.predict(new_student)

print("\n========== NEW STUDENT PREDICTION ==========")

print("Predicted final score:", round(new_prediction[0], 2))

print("\n========== PROJECT COMPLETED ==========")
