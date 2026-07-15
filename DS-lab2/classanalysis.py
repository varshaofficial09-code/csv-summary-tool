import pandas as pd
import matplotlib.pyplot as plt

# Read the generated file
df = pd.read_excel('student_marks_data.xlsx')

subjects = ['Maths', 'Science', 'English', 'Computer Science', 'Social Studies']

# --- Highest & Lowest marks per subject ---
print("=" * 50)
print("SUBJECT-WISE HIGHEST & LOWEST MARKS")
print("=" * 50)
for sub in subjects:
    highest = df.loc[df[sub].idxmax()]
    lowest = df.loc[df[sub].idxmin()]
    print(f"\n{sub}:")
    print(f"  Highest: {highest[sub]} ({highest['Name']})")
    print(f"  Lowest : {lowest[sub]} ({lowest['Name']})")

# --- Overall class performance ---
print("\n" + "=" * 50)
print("OVERALL CLASS PERFORMANCE")
print("=" * 50)
print(f"Class Average Percentage: {df['Percentage'].mean():.2f}")
print(f"Highest Percentage      : {df['Percentage'].max():.2f}")
print(f"Lowest Percentage       : {df['Percentage'].min():.2f}")
print(f"\nGrade Distribution:\n{df['Grade'].value_counts()}")

# --- Topper ---
topper = df.loc[df['Percentage'].idxmax()]
print("\n" + "=" * 50)
print("CLASS TOPPER")
print("=" * 50)
print(f"Name       : {topper['Name']}")
print(f"Student_ID : {topper['Student_ID']}")
print(f"Percentage : {topper['Percentage']}")
print(f"Grade      : {topper['Grade']}")

# --- Histogram of percentage distribution ---
plt.switch_backend('TkAgg')  # ensures a display window pops up

plt.figure(figsize=(8, 5))
plt.hist(df['Percentage'], bins=10, color='skyblue', edgecolor='black')
plt.title('Distribution of Student Percentages')
plt.xlabel('Percentage')
plt.ylabel('Number of Students')
plt.axvline(df['Percentage'].mean(), color='red', linestyle='dashed', linewidth=1,
            label=f"Average: {df['Percentage'].mean():.2f}")
plt.legend()
plt.tight_layout()

plt.savefig('percentage_histogram.png')
print("\nHistogram saved as percentage_histogram.png")

plt.show()