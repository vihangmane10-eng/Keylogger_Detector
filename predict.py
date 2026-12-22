# predict.py

import pandas as pd
import numpy as np
import joblib
import random


# ============================================================
# 1. LOAD MODEL AND PREPROCESSING FILES
# ============================================================

print("==============================================")
print(" KEYLOGGER DETECTION - TEST PREDICTION")
print("==============================================")

print("\nLoading model and preprocessing files...")

model = joblib.load("xgboost_model.pkl")
scaler = joblib.load("scaler.pkl")
label_encoder = joblib.load("label_encoder.pkl")

selected_features = pd.read_csv(
    "selected_features_final.csv"
)['Feature'].tolist()


print("Model loaded successfully.")
print(
    f"Number of selected features: "
    f"{len(selected_features)}"
)


# ============================================================
# 2. LOAD ORIGINAL DATASET
# ============================================================

print("\nLoading dataset...")

df = pd.read_csv(
    "Keylogger_Detection_Dataset.csv"
)

df.columns = df.columns.str.strip()


# ============================================================
# 3. CLEAN CLASS COLUMN
# ============================================================

df = df.dropna(
    subset=['Class']
)

df['Class'] = (
    df['Class']
    .astype(str)
    .str.strip()
    .str.lower()
)


print("\nClass Distribution:")
print(
    df['Class'].value_counts()
)


# ============================================================
# 4. SELECT RANDOM TEST TYPE
# ============================================================

test_type = random.choice(
    ["keylogger", "benign"]
)

print(
    f"\nSelected Test Type: "
    f"{test_type.upper()}"
)


sample = df[
    df['Class'] == test_type
]


if sample.empty:

    print(
        f"No data found for class: "
        f"{test_type}"
    )

    exit()


# Select one random sample
sample = sample.sample(
    n=1,
    random_state=random.randint(0, 10000)
)


actual_label = sample['Class'].iloc[0]


# ============================================================
# 5. REMOVE UNUSED COLUMNS
# ============================================================

columns_to_drop = [
    'Flow ID',
    'Source IP',
    'Destination IP',
    'Timestamp',
    'Unnamed: 0'
]


sample_features = sample.drop(
    columns=columns_to_drop,
    errors='ignore'
)


# Remove target
sample_features = sample_features.drop(
    columns=['Class'],
    errors='ignore'
)


# ============================================================
# 6. MAKE SURE ALL TRAINING FEATURES EXIST
# ============================================================

print("\nPreparing features...")


# Get the features that the scaler expects
scaler_features = list(
    scaler.feature_names_in_
)


# Add missing features
for feature in scaler_features:

    if feature not in sample_features.columns:

        sample_features[feature] = 0


# Remove unexpected features
sample_features = sample_features[
    scaler_features
]


# ============================================================
# 7. CLEAN VALUES
# ============================================================

sample_features = sample_features.replace(
    [np.inf, -np.inf],
    np.nan
)

sample_features = sample_features.fillna(
    0
)


# ============================================================
# 8. APPLY SAME SCALING USED DURING TRAINING
# ============================================================

print("Applying scaler...")

sample_scaled = scaler.transform(
    sample_features
)


sample_scaled = pd.DataFrame(
    sample_scaled,
    columns=scaler_features
)


# ============================================================
# 9. APPLY FISHER FEATURE SELECTION
# ============================================================

print("Applying Fisher feature selection...")

missing_selected = [
    feature
    for feature in selected_features
    if feature not in sample_scaled.columns
]


if missing_selected:

    print(
        "\nERROR: Some selected features are missing:"
    )

    for feature in missing_selected:
        print(feature)

    exit()


sample_selected = sample_scaled[
    selected_features
]


# ============================================================
# 10. MODEL FEATURE ORDER CHECK
# ============================================================

model_features = (
    model.get_booster().feature_names
)


if model_features is not None:

    if list(model_features) != list(
        selected_features
    ):

        print(
            "\nWARNING: Model feature order "
            "does not exactly match selected "
            "feature order."
        )

        # Reorder according to model
        sample_selected = sample_selected[
            model_features
        ]


# ============================================================
# 11. MAKE PREDICTION
# ============================================================

print("\nRunning XGBoost prediction...")

prediction = model.predict(
    sample_selected
)


prediction_probability = model.predict_proba(
    sample_selected
)


predicted_class = int(
    prediction[0]
)


# ============================================================
# 12. DECODE LABEL
# ============================================================

try:

    predicted_label = (
        label_encoder
        .inverse_transform(
            [predicted_class]
        )[0]
    )

except Exception:

    if predicted_class == 1:
        predicted_label = "keylogger"
    else:
        predicted_label = "benign"


# ============================================================
# 13. GET CONFIDENCE
# ============================================================

confidence = (
    prediction_probability[0][
        predicted_class
    ] * 100
)


# ============================================================
# 14. DISPLAY RESULT
# ============================================================

print("\n")
print("==============================================")
print(" PREDICTION RESULT")
print("==============================================")


print(
    f"\nActual Type      : "
    f"{actual_label.upper()}"
)

print(
    f"Predicted Type   : "
    f"{str(predicted_label).upper()}"
)

print(
    f"Prediction Confidence : "
    f"{confidence:.2f}%"
)


# ============================================================
# 15. CORRECT / INCORRECT
# ============================================================

if str(predicted_label).lower() == actual_label:

    print(
        "\n✔ Correct Prediction"
    )

else:

    print(
        "\n✘ Incorrect Prediction"
    )


# ============================================================
# 16. SECURITY STATUS
# ============================================================

print("\n----------------------------------------------")

if predicted_class == 1:

    print(
        "🚨 ALERT: Keylogger detected!"
    )

else:

    print(
        "✅ No keylogger detected."
    )


print("----------------------------------------------")


# ============================================================
# 17. FEATURE INFORMATION
# ============================================================

print(
    f"\nFeatures used for prediction: "
    f"{len(selected_features)}"
)

print(
    "Pipeline:"
)

print(
    "Raw Data"
    " → Cleaning"
    " → MinMaxScaler"
    " → Fisher Selection"
    " → XGBoost"
)


print("\n==============================================")
print(" PREDICTION COMPLETED")
print("==============================================")