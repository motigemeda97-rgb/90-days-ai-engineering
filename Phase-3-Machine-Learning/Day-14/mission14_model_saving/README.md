\# Model Saving and Loading with Joblib



\## Overview



This project demonstrates how to train a Machine Learning model, save it to a file, load it again, and use it to make predictions.



\## Technologies



\- Python

\- Scikit-learn

\- Joblib



\## Model Used



Linear Regression.



\## Workflow



1\. Prepare simple training data.

2\. Create a Linear Regression model.

3\. Train the model using `fit()`.

4\. Save the trained model using `joblib.dump()`.

5\. Load the saved model using `joblib.load()`.

6\. Predict a new student's score.



\## Project Structure



```text

mission14\_model\_saving/

|-- mission14\_save\_model.py

|-- student\_model.pkl

|-- README.md

```



\## Installation



```bash

pip install scikit-learn joblib

```



\## Run the Project



```bash

python mission14\_save\_model.py

```



\## Expected Output



```text

Model saved successfully!

Predicted score: 95.0

```



\## Key Learning Outcomes



\- Training a Linear Regression model.

\- Saving models with Joblib.

\- Loading previously trained models.

\- Making predictions with a saved model.

\- Understanding basic model persistence.



\## Note



This is a small educational demonstration using a simple synthetic dataset.
