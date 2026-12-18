\# Cross-Validation with Scikit-learn



\## Overview



This project demonstrates how to evaluate a Machine Learning classification model using 5-fold cross-validation.



The project uses the Iris dataset and a Decision Tree Classifier.



\## Technologies



\- Python

\- Scikit-learn



\## Dataset



The Iris dataset, a built-in Scikit-learn dataset containing flower measurements and species labels.



\## Workflow



1\. Load the Iris dataset.

2\. Separate features and target labels.

3\. Create a Decision Tree Classifier.

4\. Apply 5-fold cross-validation using `cross\_val\_score()`.

5\. Calculate individual fold accuracy scores.

6\. Calculate average accuracy.

7\. Calculate standard deviation.



\## Key Concepts



\- K-Fold Cross-Validation

\- Model Evaluation

\- Classification

\- Accuracy

\- Standard Deviation



\## Run the Project



```bash

pip install scikit-learn

python mission13\_cross\_validation.py

```



\## Expected Output



The program displays:



\- Individual fold accuracy scores.

\- Average accuracy.

\- Standard deviation.



The exact values may depend on the dataset and model configuration.



\## Key Learning Outcomes



\- Understanding why cross-validation is useful.

\- Evaluating a model across multiple data splits.

\- Using `cross\_val\_score()` in Scikit-learn.

\- Interpreting average accuracy and standard deviation.
