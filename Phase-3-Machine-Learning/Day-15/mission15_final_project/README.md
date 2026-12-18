# Student Performance AI

## Overview

An educational Machine Learning project that predicts student final scores using academic and study-related information.

This project uses a simulated dataset containing 500 student records.

## Technologies

- Python
- NumPy
- Pandas
- Scikit-learn
- Joblib

## Machine Learning Workflow

1. Generate a simulated student dataset.
2. Handle missing values.
3. Perform feature engineering.
4. Scale numerical features.
5. Encode categorical features.
6. Train a Random Forest Regressor.
7. Tune hyperparameters using GridSearchCV.
8. Perform 5-fold cross-validation.
9. Evaluate the model using MAE and R-squared.
10. Save and load the complete ML pipeline.
11. Predict a new student's score.

## Project Structure

```text
mission15_final_project/
|-- mission15_student_prediction.py
|-- student_performance_pipeline.joblib
|-- README.md
```

## Installation

Install the required libraries:

```bash
pip install numpy pandas scikit-learn joblib
```

## Run the Project

```bash
python mission15_student_prediction.py
```

## Key Learning Outcomes

- Building an end-to-end ML pipeline.
- Data preprocessing using ColumnTransformer.
- Handling missing values.
- Feature engineering.
- Random Forest regression.
- Hyperparameter tuning.
- Cross-validation and model evaluation.
- Saving and loading trained models.

## Limitation

This project uses simulated educational data. Predictions are intended for learning and demonstration, not real-world student assessment.