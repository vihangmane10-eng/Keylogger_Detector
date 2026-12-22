import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_FILE = "xgboost_model.pkl"
TEST_FILE = "preprocessed_test.csv"

RESULT_FILE = "threshold_results.csv"


# ============================================================
# HEADER
# ============================================================

print("=" * 75)
print("        XGBOOST THRESHOLD OPTIMIZATION")
print("=" * 75)


# ============================================================
# 1. LOAD TUNED MODEL
# ============================================================

print("\nLoading tuned XGBoost model...")

model = joblib.load(MODEL_FILE)

print("✔ Model loaded")


# ============================================================
# 2. GET FEATURES DIRECTLY FROM MODEL
# ============================================================

print("\nGetting features directly from saved model...")

selected_features = model.get_booster().feature_names

print(
    f"Model expects {len(selected_features)} features."
)


# ============================================================
# 3. LOAD TEST DATA
# ============================================================

print("\nLoading test data...")

test_df = pd.read_csv(TEST_FILE)

X_test = test_df.drop(
    columns=["Class"]
)

y_test = test_df["Class"]


# ============================================================
# 4. CHECK FEATURES
# ============================================================

print("\nChecking model features against test data...")

missing_features = [
    feature
    for feature in selected_features
    if feature not in X_test.columns
]

if missing_features:

    print("\nERROR: The following model features are missing:")

    for feature in missing_features:
        print(f" - {feature}")

    raise ValueError(
        "Test data does not contain all features required by the model."
    )


# ============================================================
# 5. SELECT FEATURES IN EXACT MODEL ORDER
# ============================================================

X_test = X_test[selected_features]

print(
    f"Test data shape: {X_test.shape}"
)

print(
    "✔ Feature order matches the trained model."
)


# ============================================================
# 6. GET PREDICTION PROBABILITIES
# ============================================================

print("\nCalculating prediction probabilities...")

# Class 1 = Keylogger
y_prob = model.predict_proba(
    X_test
)[:, 1]

print("✔ Probabilities calculated")


# ============================================================
# 7. TEST DIFFERENT THRESHOLDS
# ============================================================

print("\n" + "=" * 75)
print("             TESTING THRESHOLDS")
print("=" * 75)

# Lower threshold = more sensitive to keyloggers
thresholds = np.arange(
    0.20,
    0.61,
    0.05
)

results = []


for threshold in thresholds:

    # --------------------------------------------------------
    # Convert probability to class
    # --------------------------------------------------------

    y_pred = (
        y_prob >= threshold
    ).astype(int)


    # --------------------------------------------------------
    # Calculate metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )


    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    tn = cm[0][0]
    fp = cm[0][1]
    fn = cm[1][0]
    tp = cm[1][1]


    results.append({

        "Threshold": threshold,

        "Accuracy": accuracy * 100,

        "Precision": precision * 100,

        "Recall": recall * 100,

        "F1": f1 * 100,

        "True_Negative": tn,

        "False_Positive": fp,

        "False_Negative": fn,

        "True_Positive": tp
    })


# ============================================================
# 8. CREATE RESULTS TABLE
# ============================================================

results_df = pd.DataFrame(
    results
)


print("\n")

print(
    results_df[
        [
            "Threshold",
            "Accuracy",
            "Precision",
            "Recall",
            "F1"
        ]
    ].to_string(
        index=False,
        formatters={
            "Threshold": "{:.2f}".format,
            "Accuracy": "{:.2f}%".format,
            "Precision": "{:.2f}%".format,
            "Recall": "{:.2f}%".format,
            "F1": "{:.2f}%".format
        }
    )
)


# ============================================================
# 9. SAVE RESULTS
# ============================================================

results_df.to_csv(
    RESULT_FILE,
    index=False
)

print(
    f"\n✔ Results saved to {RESULT_FILE}"
)


# ============================================================
# 10. BEST RECALL
# ============================================================

best_recall_row = results_df.loc[
    results_df["Recall"].idxmax()
]


print("\n" + "=" * 75)
print("                 BEST RECALL")
print("=" * 75)

print(
    f"\nThreshold : "
    f"{best_recall_row['Threshold']:.2f}"
)

print(
    f"Accuracy  : "
    f"{best_recall_row['Accuracy']:.2f}%"
)

print(
    f"Precision : "
    f"{best_recall_row['Precision']:.2f}%"
)

print(
    f"Recall    : "
    f"{best_recall_row['Recall']:.2f}%"
)

print(
    f"F1 Score  : "
    f"{best_recall_row['F1']:.2f}%"
)


# ============================================================
# 11. BEST F1
# ============================================================

best_f1_row = results_df.loc[
    results_df["F1"].idxmax()
]


print("\n" + "=" * 75)
print("                   BEST F1")
print("=" * 75)

print(
    f"\nThreshold : "
    f"{best_f1_row['Threshold']:.2f}"
)

print(
    f"Accuracy  : "
    f"{best_f1_row['Accuracy']:.2f}%"
)

print(
    f"Precision : "
    f"{best_f1_row['Precision']:.2f}%"
)

print(
    f"Recall    : "
    f"{best_f1_row['Recall']:.2f}%"
)

print(
    f"F1 Score  : "
    f"{best_f1_row['F1']:.2f}%"
)


# ============================================================
# 12. BEST RECALL WITH 85%+ ACCURACY
# ============================================================

acceptable = results_df[
    results_df["Accuracy"] >= 85
]


if len(acceptable) > 0:

    best_balanced_row = acceptable.loc[
        acceptable["Recall"].idxmax()
    ]


    print("\n" + "=" * 75)
    print("       BEST RECALL WITH 85%+ ACCURACY")
    print("=" * 75)

    print(
        f"\nThreshold : "
        f"{best_balanced_row['Threshold']:.2f}"
    )

    print(
        f"Accuracy  : "
        f"{best_balanced_row['Accuracy']:.2f}%"
    )

    print(
        f"Precision : "
        f"{best_balanced_row['Precision']:.2f}%"
    )

    print(
        f"Recall    : "
        f"{best_balanced_row['Recall']:.2f}%"
    )

    print(
        f"F1 Score  : "
        f"{best_balanced_row['F1']:.2f}%"
    )


# ============================================================
# 13. CONFUSION MATRIX FOR BEST RECALL
# ============================================================

best_threshold = (
    best_recall_row["Threshold"]
)

best_prediction = (
    y_prob >= best_threshold
).astype(int)


best_cm = confusion_matrix(
    y_test,
    best_prediction
)


print("\n" + "=" * 75)
print("       CONFUSION MATRIX - BEST RECALL")
print("=" * 75)

print(best_cm)

print(
    "\n                Predicted"
)

print(
    "              Benign  Keylogger"
)

print(
    f"Actual Benign   "
    f"{best_cm[0][0]:7d}  "
    f"{best_cm[0][1]:9d}"
)

print(
    f"Actual Keylog   "
    f"{best_cm[1][0]:7d}  "
    f"{best_cm[1][1]:9d}"
)


# ============================================================
# 14. FINAL MESSAGE
# ============================================================

print("\n" + "=" * 75)
print("              THRESHOLD ANALYSIS COMPLETE")
print("=" * 75)

print(
    "\n✔ Existing tuned XGBoost model was used."
)

print(
    "✔ No model retraining was performed."
)

print(
    "✔ Model feature names were used directly."
)

print(
    "✔ Multiple probability thresholds were tested."
)

print(
    "✔ Keylogger recall was prioritized for analysis."
)

print("\n✔ Done!")