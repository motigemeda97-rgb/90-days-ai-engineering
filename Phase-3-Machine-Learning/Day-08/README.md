\# Day 08 â€” Cross-Validation



\## Overview



Day 08 introduces cross-validation, a model evaluation technique used to understand how well a machine learning model performs across different data splits.



The mission uses Linear Regression and 5-fold cross-validation to evaluate predictions of student exam scores.



\## Learning Objectives



\- Understand cross-validation.

\- Learn how K-Fold cross-validation works.

\- Use Scikit-learn's cross\_val\_score function.

\- Evaluate regression models across multiple folds.

\- Understand Mean Absolute Error (MAE).

\- Calculate average validation error.



\## Mission File



\### `mission08\_cross\_validation.py`



The script performs the following tasks:



1\. Creates study-hours and exam-score data.

2\. Initializes a LinearRegression model.

3\. Performs 5-fold cross-validation using `cross\_val\_score`.

4\. Uses negative mean absolute error as the scoring metric.

5\. Converts negative MAE scores into positive values.

6\. Displays the MAE for each fold.

7\. Calculates and displays the average MAE.



\## Key Concepts



| Concept | Description |

|---|---|

| Cross-Validation | Evaluating a model across multiple data splits |

| K-Fold | Dividing data into K folds |

| 5-Fold CV | Training and validating across five folds |

| Linear Regression | Predicting numerical values |

| cross\_val\_score | Evaluates a model using cross-validation |

| MAE | Measures average absolute prediction error |



\## Technologies



\- Python

\- Scikit-learn



\## How to Run



Open PowerShell in the Day-08 folder and run:



```powershell

python mission08\_cross\_validation.py

```



\## Outcome



Practiced evaluating a Linear Regression model using 5-fold cross-validation and comparing validation errors across folds.
