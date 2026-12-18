\# Day 07 â€” Overfitting and Underfitting



\## Overview



Day 07 explores two important machine learning problems: overfitting and underfitting.



The mission compares a simple Decision Tree Regressor with a more complex Decision Tree Regressor to understand how model complexity affects training and testing performance.



\## Learning Objectives



\- Understand overfitting and underfitting.

\- Understand the effect of model complexity.

\- Train and evaluate Decision Tree Regressors.

\- Split data into training and testing sets.

\- Compare training and testing errors.

\- Understand Mean Absolute Error (MAE).

\- Learn the importance of model generalization.



\## Mission File



\### `mission07\_overfitting\_underfitting.py`



The script performs the following tasks:



1\. Creates study-hours and exam-score data.

2\. Splits the dataset into training and testing sets (80% training, 20% testing).

3\. Creates a simple Decision Tree Regressor with `max\_depth=1`.

4\. Trains the simple model and calculates training and testing MAE.

5\. Creates a more complex Decision Tree Regressor using default settings.

6\. Trains the complex model and calculates training and testing MAE.

7\. Compares the results to understand model behavior.



\## Key Concepts



| Concept | Description |

|---|---|

| Overfitting | Learning training data too closely, reducing generalization |

| Underfitting | Failing to learn important patterns in the data |

| Decision Tree Regressor | Predicts numerical values using decision rules |

| Model Complexity | The capacity of a model to learn patterns |

| Train/Test Split | Separating data for training and evaluation |

| MAE | Measures average absolute prediction error |

| Generalization | Performing well on unseen data |



\## Technologies



\- Python

\- Scikit-learn



\## How to Run



Open PowerShell in the Day-07 folder and run:



```powershell

python mission07\_overfitting\_underfitting.py

```



\## Outcome



Practiced comparing models with different complexity levels and evaluating their training and testing errors to understand overfitting, underfitting, and generalization.
