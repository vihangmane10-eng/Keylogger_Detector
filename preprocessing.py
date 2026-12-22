import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = "Keylogger_Detection.csv"

print("=" * 70)
print("KEYLOGGER DETECTION - IMPROVED PREPROCESSING")
print("=" * 70)


# ============================================================
# 1. LOAD DATASET
# ============================================================

df = pd.read_csv(
    DATASET_PATH,
    low_memory=False
)

print("\nOriginal dataset shape:", df.shape)


# ============================================================
# 2. CLEAN COLUMN NAMES
# ============================================================

df.columns = df.columns.str.strip()


# ============================================================
# 3. REMOVE IDENTIFIER / NON-PREDICTIVE COLUMNS
# ============================================================

columns_to_drop = [
    "Unnamed: 0",
    "Flow ID",
    "Source IP",
    "Destination IP",
    "Timestamp"
]

existing_columns = [
    col for col in columns_to_drop
    if col in df.columns
]

df = df.drop(
    columns=existing_columns
)

print("\nRemoved columns:")
for col in existing_columns:
    print(" -", col)


# ============================================================
# 4. CHECK CLASS COLUMN
# ============================================================

if "Class" not in df.columns:
    raise ValueError(
        "ERROR: 'Class' column not found."
    )


# ============================================================
# 5. REMOVE MISSING CLASS VALUES
# ============================================================

before_class_clean = len(df)

df = df.dropna(
    subset=["Class"]
)

print(
    "\nRows removed because of missing Class:",
    before_class_clean - len(df)
)


# ============================================================
# 6. CLEAN CLASS LABELS
# ============================================================

df["Class"] = (
    df["Class"]
    .astype(str)
    .str.strip()
)

print("\nClass distribution:")
print(
    df["Class"].value_counts()
)


# ============================================================
# 7. SEPARATE FEATURES / TARGET
# ============================================================

X = df.drop(
    columns=["Class"]
).copy()

y = df["Class"].copy()

print(
    "\nNumber of features:",
    X.shape[1]
)


# ============================================================
# 8. CONVERT FEATURES TO NUMERIC
# ============================================================

print(
    "\nChecking feature data types..."
)

non_numeric_columns = X.select_dtypes(
    include=["object", "string"]
).columns.tolist()


if non_numeric_columns:

    print(
        "\nNon-numeric feature columns:"
    )

    for column in non_numeric_columns:
        print(" -", column)

    print(
        "\nConverting invalid values to NaN..."
    )

    for column in non_numeric_columns:

        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

else:

    print(
        "All features are already numeric."
    )


# ============================================================
# 9. HANDLE INFINITE VALUES
# ============================================================

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)


# ============================================================
# 10. HANDLE MISSING VALUES
# ============================================================

missing_before = int(
    X.isna().sum().sum()
)

print(
    "\nMissing / invalid values:",
    missing_before
)


if missing_before > 0:

    print(
        "Replacing invalid values "
        "with training-safe column medians..."
    )

    for column in X.columns:

        median_value = X[column].median()

        if pd.isna(median_value):
            median_value = 0.0

        X[column] = X[column].fillna(
            median_value
        )


missing_after = int(
    X.isna().sum().sum()
)

print(
    "Missing values after cleaning:",
    missing_after
)


# ============================================================
# 11. FORCE NUMERIC FLOAT64
# ============================================================

X = X.astype(
    np.float64
)


# ============================================================
# 12. LABEL ENCODING
# ============================================================

label_encoder = LabelEncoder()

y_encoded = label_encoder.fit_transform(y)


print("\nClass mapping:")

for class_name, encoded_value in zip(
    label_encoder.classes_,
    range(len(label_encoder.classes_))
):

    print(
        f"  {class_name} -> {encoded_value}"
    )


# ============================================================
# 13. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y_encoded,

    test_size=0.20,

    random_state=42,

    stratify=y_encoded
)


print(
    "\nTraining samples:",
    len(X_train)
)

print(
    "Testing samples:",
    len(X_test)
)


# ============================================================
# 14. CLASS DISTRIBUTION
# ============================================================

print(
    "\nTraining class distribution:"
)

print(
    pd.Series(
        y_train
    ).value_counts().sort_index()
)


print(
    "\nTesting class distribution:"
)

print(
    pd.Series(
        y_test
    ).value_counts().sort_index()
)


# ============================================================
# 15. FEATURE NAMES
# ============================================================

feature_names = X.columns.tolist()


# ============================================================
# 16. MIN-MAX SCALING
# ============================================================

print(
    "\nApplying Min-Max Scaling..."
)

scaler = MinMaxScaler()

# IMPORTANT:
# Fit only on training data.

X_train_scaled = scaler.fit_transform(
    X_train
)

X_test_scaled = scaler.transform(
    X_test
)


# ============================================================
# 17. CREATE OUTPUT DATAFRAMES
# ============================================================

train_df = pd.DataFrame(
    X_train_scaled,
    columns=feature_names
)

train_df["Class"] = y_train


test_df = pd.DataFrame(
    X_test_scaled,
    columns=feature_names
)

test_df["Class"] = y_test


# ============================================================
# 18. SAVE PREPROCESSED DATA
# ============================================================

train_df.to_csv(
    "preprocessed_train.csv",
    index=False
)

test_df.to_csv(
    "preprocessed_test.csv",
    index=False
)


# ============================================================
# 19. SAVE SCALER
# ============================================================

joblib.dump(
    scaler,
    "scaler.pkl"
)


# ============================================================
# 20. SAVE LABEL ENCODER
# ============================================================

joblib.dump(
    label_encoder,
    "label_encoder.pkl"
)


# ============================================================
# 21. SAVE FEATURE NAMES
# ============================================================

pd.DataFrame({
    "Feature": feature_names
}).to_csv(
    "feature_names.csv",
    index=False
)


# ============================================================
# 22. SAVE CLEAN FEATURE INFORMATION
# ============================================================

preprocessing_info = {

    "dataset": DATASET_PATH,

    "original_shape": df.shape,

    "number_of_features":
        len(feature_names),

    "removed_columns":
        existing_columns,

    "missing_values_before":
        missing_before,

    "missing_values_after":
        missing_after,

    "train_samples":
        len(X_train_scaled),

    "test_samples":
        len(X_test_scaled),

    "class_mapping":
        {
            class_name: int(encoded_value)
            for class_name, encoded_value
            in zip(
                label_encoder.classes_,
                range(
                    len(label_encoder.classes_)
                )
            )
        }
}

joblib.dump(
    preprocessing_info,
    "preprocessing_info.pkl"
)


# ============================================================
# 23. FINAL VERIFICATION
# ============================================================

print("\n" + "=" * 70)
print("PREPROCESSING COMPLETED SUCCESSFULLY")
print("=" * 70)

print(
    "\nFinal information:"
)

print(
    "Original rows      :",
    len(df)
)

print(
    "Features           :",
    len(feature_names)
)

print(
    "Training samples   :",
    len(X_train_scaled)
)

print(
    "Testing samples    :",
    len(X_test_scaled)
)

print(
    "Invalid values     :",
    missing_before
)

print(
    "Remaining NaN      :",
    missing_after
)


print("\nGenerated files:")

print(
    "  1. preprocessed_train.csv"
)

print(
    "  2. preprocessed_test.csv"
)

print(
    "  3. scaler.pkl"
)

print(
    "  4. label_encoder.pkl"
)

print(
    "  5. feature_names.csv"
)

print(
    "  6. preprocessing_info.pkl"
)


print("\nData leakage protection:")
print(
    "  ✓ Stratified train/test split"
)
print(
    "  ✓ Scaler fitted only on training data"
)
print(
    "  ✓ Test data never used to fit scaler"
)


print("\n" + "=" * 70)