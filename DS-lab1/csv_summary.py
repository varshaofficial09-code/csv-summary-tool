import pandas as pd
import io

# Sample CSV data (built into the program, no external file needed)
csv_data = """Name,Age,City,Salary
Ravi,23,Bangalore,45000
Priya,25,Mumbai,52000
Aman,22,Delhi,39000
Sneha,24,Bangalore,47000
Kiran,26,Chennai,60000
Divya,23,Mumbai,41000
Rohit,27,Delhi,55000
Meera,21,Chennai,38000
Arjun,25,Bangalore,49000
Sana,24,Mumbai,51000
"""

# i. Load CSV into a DataFrame
df = pd.read_csv(io.StringIO(csv_data))

# Display first 10 rows
print("First 10 rows:")
print(df.head(10))

# Number of rows and columns
rows, cols = df.shape
print(f"\nNumber of rows: {rows}")
print(f"Number of columns: {cols}")

# Summary statistics for all numerical columns
print("\nSummary statistics (numerical columns):")
print(df.describe())