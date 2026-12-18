\# Day 10 â€” Feature Engineering and Data Preprocessing



\## Overview



Day 10 focuses on preparing real-world-style data for machine learning. The mission demonstrates feature engineering, handling numerical and categorical features, and building a complete machine learning pipeline.



\## Learning Objectives



\- Understand feature engineering.

\- Separate input features and target variables.

\- Split data into training and testing sets.

\- Handle missing numerical and categorical values.

\- Apply feature scaling.

\- Convert categorical data into numerical representations.

\- Combine preprocessing steps using ColumnTransformer.

\- Build an end-to-end machine learning pipeline.

\- Evaluate regression models.



\## Mission File



\### `mission10\_feature\_engineering.py`



The script performs the following tasks:



1\. Creates a student performance dataset using Pandas.

2\. Engineers a new feature called `study\_efficiency`.

3\. Separates the input features (`X`) from the target (`y`).

4\. Splits the dataset into training and testing sets (75% training, 25% testing).

5\. Identifies numerical and categorical columns.

6\. Builds a numerical preprocessing pipeline using:

&#x20;  - SimpleImputer with median strategy.

&#x20;  - StandardScaler.

7\. Builds a categorical preprocessing pipeline using:

&#x20;  - SimpleImputer with most-frequent strategy.

&#x20;  - OneHotEncoder with unknown-category handling.

8\. Combines both pipelines using ColumnTransformer.

9\. Builds a complete Pipeline with a RandomForestRegressor.

10\. Trains the model, generates predictions, and evaluates performance.



\## Key Concepts



| Concept | Description |

|---|---|

| Feature Engineering | Creating useful input features from existing data |

| Train/Test Split | Separating data for training and evaluation |

| SimpleImputer | Handling missing values |

| StandardScaler | Standardizing numerical features |

| OneHotEncoder | Encoding categorical features |

| Pipeline | Combining preprocessing and modeling steps |

| ColumnTransformer | Applying different transformations to different columns |

| Random Forest Regressor | An ensemble model for predicting numerical values |

| MAE | Mean Absolute Error |

| RÂ² Score | Measures how well the model explains target variation |



\## Technologies



\- Python

\- Pandas

\- Scikit-learn



\## How to Run



Open PowerShell in the Day-10 folder and run:



```powershell

python mission10\_feature\_engineering.py

```



\## Evaluation Metrics



The script reports:



\- Actual test scores.

\- Predicted scores.

\- Mean Absolute Error (MAE).

\- RÂ² Score.



\## Outcome



Practiced feature engineering, numerical and categorical preprocessing, and building an end-to-end regression pipeline using Scikit-learn.
