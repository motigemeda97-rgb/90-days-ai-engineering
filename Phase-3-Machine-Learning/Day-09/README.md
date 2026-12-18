\# Day 09 â€” Hyperparameter Tuning



\## Overview



Day 09 focuses on improving machine learning models through hyperparameter tuning. The mission uses GridSearchCV to search for suitable Decision Tree Regressor settings.



\## Learning Objectives



\- Understand hyperparameters.

\- Learn how GridSearchCV works.

\- Apply cross-validation during model selection.

\- Compare different model configurations.

\- Understand negative MAE scoring.

\- Evaluate a selected model on unseen test data.



\## Mission File



\### `mission09\_hyperparameter\_tuning.py`



The script performs the following tasks:



1\. Creates study-hours and exam-score data.

2\. Splits the data into training and testing sets (80% training, 20% testing).

3\. Creates a DecisionTreeRegressor.

4\. Defines a parameter grid:

&#x20;  - `max\_depth`: 1, 2, 3, and None.

&#x20;  - `min\_samples\_split`: 2, 3, and 4.

5\. Uses GridSearchCV with 3-fold cross-validation.

6\. Selects the best hyperparameters using negative mean absolute error scoring.

7\. Displays the best parameters and cross-validation MAE.

8\. Evaluates the selected model on the test dataset using MAE.



\## Key Concepts



| Concept | Description |

|---|---|

| Hyperparameter | A model setting chosen before training |

| GridSearchCV | Searches combinations of hyperparameters |

| Cross-Validation | Evaluates models across multiple data splits |

| Decision Tree Regressor | Predicts numerical values using decision rules |

| MAE | Measures average absolute prediction error |

| Test Set | Data held out for final model evaluation |



\## Technologies



\- Python

\- Scikit-learn



\## How to Run



Open PowerShell in the Day-09 folder and run:



```powershell

python mission09\_hyperparameter\_tuning.py

```



\## Outcome



Practiced hyperparameter optimization using GridSearchCV, cross-validation, and final test-set evaluation.
