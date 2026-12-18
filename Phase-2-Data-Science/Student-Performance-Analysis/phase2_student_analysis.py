import pandas as pd
import matplotlib.pyplot as plt

# 1. Create dataset
data = {
    "Name": ["Moti", "Abel", "Sara", "John", "Hana",
             "David", "Liya", "Miki", "Moti"],
    "Department": ["Software", "CS", "IT", "CS", "IT",
                   "Software", "Software", "CS", "Software"],
    "Study_Hours": [5, 3, 6, 4, 7, 2, 8, 4, 5],
    "Score": [90, 75, 85, 80, 95, 60, 98, 70, 90]
}

df = pd.DataFrame(data)

# 2. Inspect dataset
print("Original Dataset:")
print(df)

print("\nDataset Information:")
print(df.info())

# 3. Remove duplicates
df = df.drop_duplicates()

# 4. Analyze student performance
print("\nAverage Score:", df["Score"].mean())

print("\nHighest Score:")
print(df["Score"].max())

print("\nDepartment Performance:")
print(df.groupby("Department")["Score"].mean())

# 5. Identify top students
top_students = df.sort_values(
    by="Score",
    ascending=False
)

print("\nStudent Ranking:")
print(top_students[["Name", "Score"]])

# 6. Analyze study hours
print("\nStudy Hours and Scores:")
print(df[["Study_Hours", "Score"]].corr())

# 7. Visualize scores
df["Score"].hist(bins=5)

plt.title("Student Score Distribution")
plt.xlabel("Score")
plt.ylabel("Number of Students")

plt.show()

# 8. Save cleaned dataset
df.to_csv("cleaned_student_data.csv", index=False)

print("\nAnalysis completed successfully!")