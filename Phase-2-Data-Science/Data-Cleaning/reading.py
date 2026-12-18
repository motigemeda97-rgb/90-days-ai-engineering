import pandas as pd

# Load dataset
df = pd.read_csv("students.csv")

# Inspect dataset
print("Original data:")
print(df.head())

# Remove duplicate rows
df = df.drop_duplicates()

# Fill missing scores with the average
df["Score"] = df["Score"].fillna(df["Score"].mean())

# Sort by score
df = df.sort_values(by="Score", ascending=False)

# Save cleaned dataset
df.to_csv("cleaned_students.csv", index=False)

print("\nCleaned data:")
print(df.head())