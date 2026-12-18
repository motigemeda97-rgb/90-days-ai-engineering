import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("students.csv")

# Understand the dataset
print("Dataset shape:", df.shape)
print(df.head())
print(df.info())

# Check data quality
print("Missing values:")
print(df.isnull().sum())

print("Duplicates:", df.duplicated().sum())

# Statistical analysis
print(df.describe())

# Correlation
print(df.corr(numeric_only=True))

# Visualization
df["Score"].hist(bins=10)
plt.title("Score Distribution")
plt.show()