\# Day 11 â€” Classification and Model Evaluation



\## Overview



Day 11 introduces classification, a supervised machine learning task used to predict categories or classes.



The exercises use simple student study-hours data to demonstrate PASS/FAIL classification.



\## Learning Objectives



\- Understand classification in machine learning.

\- Implement Logistic Regression.

\- Implement Decision Tree Classification.

\- Split data into training and testing sets.

\- Evaluate classification models.

\- Understand accuracy, precision, recall, F1 score, and confusion matrices.

\- Compare classification algorithms.



\## Mission Files



\### 1. `mission11\_logistic\_regression.py`

\- Trains a Logistic Regression classifier.

\- Predicts a student's PASS/FAIL class.

\- Displays prediction probabilities.



\### 2. `mission11\_decision\_tree\_classifier.py`

\- Trains a Decision Tree classifier.

\- Predicts a class using learned decision rules.

\- Uses `random\_state=42` for reproducibility.



\### 3. `mission11\_model\_evaluation.py`

\- Evaluates sample classification predictions.

\- Calculates accuracy, precision, recall, and F1 score.

\- Displays a confusion matrix.



\### 4. `mission11\_classification\_project.py`

\- Splits student data into training and testing sets.

\- Compares Logistic Regression and Decision Tree.

\- Evaluates both models using classification metrics.

\- Predicts the class for a student with 4.5 study hours.



\## Key Concepts



| Concept | Description |

|---|---|

| Classification | Predicting categories or classes |

| Logistic Regression | A classification algorithm |

| Decision Tree | A model based on decision rules |

| Train/Test Split | Separating data for training and evaluation |

| Accuracy | Overall proportion of correct predictions |

| Precision | Correct positive predictions among predicted positives |

| Recall | Correct positive predictions among actual positives |

| F1 Score | Harmonic mean of precision and recall |

| Confusion Matrix | Summary of classification predictions |



\## Technologies



\- Python

\- Scikit-learn



\## How to Run



Open PowerShell in the Day-11 folder and run any mission:



```powershell

python mission11\_logistic\_regression.py

python mission11\_decision\_tree\_classifier.py

python mission11\_model\_evaluation.py

python mission11\_classification\_project.py

```



\## Important Note



The student PASS/FAIL examples use small educational datasets for learning. They are not validated systems for making real student performance decisions.



\## Outcome



Completed introductory classification exercises and practiced evaluating and comparing machine learning classifiers.
