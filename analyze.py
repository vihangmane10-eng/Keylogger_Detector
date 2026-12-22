import pandas as pd

df = pd.read_csv("Keylogger_Detection.csv")

print("\n===== DATASET SUMMARY =====")
print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\n===== COLUMNS =====")
for i, col in enumerate(df.columns, 1):
    print(i, col)

print("\n===== CLASS DISTRIBUTION =====")
print(df["Class"].value_counts(dropna=False))

print("\n===== DATA TYPES =====")
print(df.dtypes.value_counts())

print("\n===== MISSING VALUES =====")
print("Total missing:", df.isna().sum().sum())

print("\n===== DUPLICATES =====")
print("Duplicate rows:", df.duplicated().sum())

print("\n===== FIRST 5 ROWS =====")
print(df.head())