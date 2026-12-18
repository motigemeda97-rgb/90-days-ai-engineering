\# Classification Algorithms: KNN, SVM, and Model Comparison



\## Overview



This day focuses on practical classification algorithms and comparing their performance using Python and Scikit-learn.



The exercises cover K-Nearest Neighbors (KNN), Support Vector Machines (SVM), feature scaling, and classification model comparison.



\## Technologies



\- Python

\- Scikit-learn



\## Projects



\### 1. Basic KNN Classification



File: `mission12\_knn.py`



\- Creates a KNN classifier with K=3.

\- Trains the model using simple educational data.

\- Predicts a PASS or FAIL class.



\### 2. Comparing K Values



File: `mission12\_knn\_best\_k.py`



\- Tests K values of 1, 3, 5, and 7.

\- Uses a training and testing split.

\- Applies StandardScaler through a Pipeline.

\- Compares model accuracy for different K values.



\### 3. KNN with Feature Scaling



File: `mission12\_knn\_scaling.py`



\- Uses study hours and attendance as features.

\- Applies StandardScaler.

\- Combines scaling and KNN in a Pipeline.

\- Predicts a new example.



\### 4. Support Vector Machine



File: `mission12\_svm.py`



\- Implements an SVM classifier.

\- Uses a linear kernel.

\- Applies feature scaling through a Pipeline.

\- Predicts a new example.



\### 5. Classification Model Comparison



File: `mission12\_classification\_comparison.py`



Uses the Breast Cancer dataset to compare:



\- Logistic Regression

\- Decision Tree

\- K-Nearest Neighbors

\- Support Vector Machine



The models are trained and evaluated using test accuracy.



\## Key Concepts Learned



\- K-Nearest Neighbors (KNN)

\- Choosing the K value

\- Feature scaling with StandardScaler

\- Support Vector Machines (SVM)

\- Linear kernels

\- Scikit-learn Pipelines

\- Logistic Regression

\- Decision Tree Classification

\- Train-test splitting

\- Model accuracy and comparison



\## Installation



```bash

pip install numpy scikit-learn

```



\## Run the Projects



Run each script from the Day-12 directory:



```bash

python mission12\_knn.py

python mission12\_knn\_best\_k.py

python mission12\_knn\_scaling.py

python mission12\_svm.py

python mission12\_classification\_comparison.py

```



\## Key Learning Outcomes



\- Building classification models using Scikit-learn.

\- Understanding how KNN makes predictions.

\- Comparing different K values.

\- Understanding why feature scaling matters.

\- Implementing SVM classification.

\- Comparing multiple classification algorithms.



\## Note



The student PASS/FAIL exercises use small educational datasets. Their predictions are demonstrations of classification concepts, not validated real-world student performance assessments.
