import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

from xgboost import XGBClassifier


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_FILE = "Keylogger_Detection.csv"

# NEW MODEL FILES
# Existing xgboost_model.pkl is NOT touched.

MODEL_FILE = "network_xgboost_model.pkl"
SCALER_FILE = "network_scaler.pkl"
FEATURE_FILE = "network_selected_features.csv"
FISHER_FILE = "network_fisher_scores.csv"
THRESHOLD_FILE = "network_threshold.pkl"
MAPPING_FILE = "network_feature_mapping.json"
MANIFEST_FILE = "network_feature_manifest.json"
THRESHOLD_RESULTS_FILE = "network_threshold_results.csv"

RANDOM_STATE = 42
TOP_K = 70


# ============================================================
# LIVE NETWORK FEATURES
# ============================================================

LIVE_NETWORK_FEATURES = [

    "Destination Port",
    "Protocol",
    "Flow Duration",

    "Total Fwd Packets",
    "Total Backward Packets",

    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",

    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Fwd Packet Length Mean",
    "Fwd Packet Length Std",

    "Bwd Packet Length Max",
    "Bwd Packet Length Min",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Std",

    "Flow Bytes/s",
    "Flow Packets/s",

    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",

    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Fwd IAT Min",

    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Bwd IAT Max",
    "Bwd IAT Min",

    "Fwd PSH Flags",
    "Bwd PSH Flags",
    "Fwd URG Flags",
    "Bwd URG Flags",

    "Fwd Header Length",
    "Bwd Header Length",

    "Fwd Packets/s",
    "Bwd Packets/s",

    "Min Packet Length",
    "Max Packet Length",
    "Packet Length Mean",
    "Packet Length Std",
    "Packet Length Variance",

    "FIN Flag Count",
    "SYN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
    "URG Flag Count",
    "CWE Flag Count",
    "ECE Flag Count",

    "Down/Up Ratio",
    "Average Packet Size",
    "Avg Fwd Segment Size",
    "Avg Bwd Segment Size",

    "Subflow Fwd Packets",
    "Subflow Fwd Bytes",
    "Subflow Bwd Packets",
    "Subflow Bwd Bytes",

    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",

    "act_data_pkt_fwd",
    "min_seg_size_forward",

    "Active Mean",
    "Active Std",
    "Active Max",
    "Active Min",

    "Idle Mean",
    "Idle Std",
    "Idle Max",
    "Idle Min"
]


# ============================================================
# NORMALIZE COLUMN NAME
# ============================================================

def normalize_column_name(name):

    name = str(name)

    # Remove BOM
    name = name.replace("\ufeff", "")

    name = name.strip().lower()

    # Make different separators equivalent
    for character in [
        " ",
        "_",
        "-",
        ".",
        "/",
        "\\",
        "(",
        ")",
        ":"
    ]:
        name = name.replace(character, "")

    return name


# ============================================================
# BUILD COLUMN MAPPING
# ============================================================

def build_column_mapping(actual_columns):

    normalized_actual = {}

    for column in actual_columns:

        normalized = normalize_column_name(
            column
        )

        normalized_actual[normalized] = column


    mapping = {}

    for feature in LIVE_NETWORK_FEATURES:

        normalized_feature = (
            normalize_column_name(
                feature
            )
        )

        if normalized_feature in normalized_actual:

            mapping[feature] = (
                normalized_actual[
                    normalized_feature
                ]
            )

    return mapping


# ============================================================
# FISHER SCORE
# ============================================================

def calculate_fisher_scores(X, y):

    results = []

    classes = np.unique(y)

    for feature in X.columns:

        values = pd.to_numeric(
            X[feature],
            errors="coerce"
        )

        values = values.replace(
            [np.inf, -np.inf],
            np.nan
        )

        values = values.fillna(0)

        overall_mean = values.mean()

        numerator = 0.0
        denominator = 0.0

        for class_value in classes:

            class_values = values[
                y == class_value
            ]

            if len(class_values) == 0:
                continue

            class_mean = class_values.mean()

            class_variance = (
                class_values.var()
            )

            class_count = len(
                class_values
            )

            numerator += (
                class_count *
                (
                    class_mean -
                    overall_mean
                ) ** 2
            )

            denominator += (
                class_count *
                class_variance
            )

        score = (
            numerator /
            (denominator + 1e-8)
        )

        results.append({
            "Feature": feature,
            "Fisher_Score": score
        })

    result = pd.DataFrame(results)

    result.sort_values(
        "Fisher_Score",
        ascending=False,
        inplace=True
    )

    result.reset_index(
        drop=True,
        inplace=True
    )

    return result


# ============================================================
# START
# ============================================================

print("=" * 75)
print("NETWORK-BASED XGBOOST TRAINING")
print("=" * 75)


if not os.path.exists(DATASET_FILE):

    raise FileNotFoundError(
        "\nDataset not found:\n"
        f"{DATASET_FILE}\n\n"
        "Put Keylogger_Detection.csv in the "
        "same folder as xgboost_model.py."
    )


# ============================================================
# READ HEADER
# ============================================================

print("\nReading dataset header...")

header = pd.read_csv(
    DATASET_FILE,
    nrows=0
)

actual_columns = list(
    header.columns
)


# Remove BOM / whitespace only for display
display_columns = [
    str(column)
    .replace("\ufeff", "")
    .strip()
    for column in actual_columns
]


print(
    "\nActual dataset columns:",
    len(display_columns)
)


# ============================================================
# PRINT ACTUAL COLUMNS
# ============================================================

print("\n" + "=" * 75)
print("ACTUAL DATASET COLUMNS")
print("=" * 75)

for number, column in enumerate(
    display_columns,
    start=1
):

    print(
        f"{number:03d}. {column}"
    )


# ============================================================
# FIND CLASS COLUMN
# ============================================================

class_column = None

for actual in actual_columns:

    normalized = normalize_column_name(
        actual
    )

    if normalized in [
        "class",
        "label"
    ]:

        class_column = actual
        break


if class_column is None:

    raise ValueError(
        "\nCould not find Class or Label column."
    )


print(
    "\nClass column:",
    class_column
)


# ============================================================
# FEATURE MAPPING
# ============================================================

feature_mapping = build_column_mapping(
    actual_columns
)


available_features = list(
    feature_mapping.keys()
)


missing_features = [
    feature
    for feature in LIVE_NETWORK_FEATURES
    if feature not in feature_mapping
]


print("\n" + "=" * 75)
print("LIVE NETWORK FEATURE MATCHING")
print("=" * 75)


print(
    "\nCandidate features:",
    len(LIVE_NETWORK_FEATURES)
)

print(
    "Matched features:",
    len(available_features)
)

print(
    "Missing features:",
    len(missing_features)
)


print("\nMatched features:")

for canonical, actual in (
    feature_mapping.items()
):

    print(
        f"  {canonical}  ->  {actual}"
    )


print("\nMissing features:")

for feature in missing_features:

    print(
        "  -",
        feature
    )


# ============================================================
# IMPORTANT:
# LOAD THE DATASET NORMALLY
# ============================================================

print("\n" + "=" * 75)
print("LOADING DATASET")
print("=" * 75)

print(
    "\nLoading CSV normally."
)

print(
    "This version deliberately does NOT use usecols."
)

print(
    "That avoids the column-name mismatch error."
)


df = pd.read_csv(
    DATASET_FILE,
    low_memory=False
)


print(
    "\nDataset loaded successfully."
)

print(
    "Rows:",
    len(df)
)

print(
    "Columns:",
    len(df.columns)
)


# ============================================================
# NORMALIZE ACTUAL COLUMN NAMES
# ============================================================

# Build a clean lookup from normalized name
# to actual dataframe column.

df_column_lookup = {}

for column in df.columns:

    normalized = normalize_column_name(
        column
    )

    df_column_lookup[
        normalized
    ] = column


# Rebuild mapping using the loaded dataframe

feature_mapping = {}

for feature in LIVE_NETWORK_FEATURES:

    normalized = normalize_column_name(
        feature
    )

    if normalized in df_column_lookup:

        feature_mapping[feature] = (
            df_column_lookup[
                normalized
            ]
        )


available_features = list(
    feature_mapping.keys()
)


# ============================================================
# CLASS COLUMN AGAIN
# ============================================================

class_column = None

for column in df.columns:

    normalized = normalize_column_name(
        column
    )

    if normalized in [
        "class",
        "label"
    ]:

        class_column = column
        break


if class_column is None:

    raise ValueError(
        "\nClass/Label column was not found "
        "after loading the dataset."
    )


# ============================================================
# CHECK FEATURE COUNT
# ============================================================

if len(available_features) < 10:

    print(
        "\nOnly",
        len(available_features),
        "network features were matched."
    )

    print(
        "\nThe model cannot safely be trained."
    )

    print(
        "The actual columns printed above "
        "will tell us what the dataset uses."
    )

    raise ValueError(
        "\nNot enough matching network features."
    )


# ============================================================
# CREATE X
# ============================================================

X = pd.DataFrame()

for canonical_feature in available_features:

    actual_column = (
        feature_mapping[
            canonical_feature
        ]
    )

    X[canonical_feature] = (
        pd.to_numeric(
            df[actual_column],
            errors="coerce"
        )
    )


# ============================================================
# CREATE Y
# ============================================================

y_raw = (
    df[class_column]
    .astype(str)
    .str.strip()
)


# ============================================================
# CLEAN FEATURES
# ============================================================

print("\n" + "=" * 75)
print("CLEANING DATA")
print("=" * 75)


X.replace(
    [np.inf, -np.inf],
    np.nan,
    inplace=True
)


missing_values = int(
    X.isna().sum().sum()
)


X.fillna(
    0,
    inplace=True
)


print(
    "\nMissing/invalid feature values:",
    missing_values
)


# ============================================================
# CLASS INFORMATION
# ============================================================

print("\n" + "=" * 75)
print("CLASS DISTRIBUTION")
print("=" * 75)


class_counts = (
    y_raw.value_counts()
)


print(
    class_counts
)


unique_classes = list(
    y_raw.unique()
)


if len(unique_classes) != 2:

    raise ValueError(
        "\nThis script expects exactly "
        "two classes.\n"
        f"Found: {unique_classes}"
    )


keylogger_classes = [
    value
    for value in unique_classes
    if "keylogger" in value.lower()
]


if len(keylogger_classes) != 1:

    raise ValueError(
        "\nCould not identify the Keylogger class.\n"
        f"Classes found: {unique_classes}"
    )


keylogger_class = (
    keylogger_classes[0]
)


benign_class = [
    value
    for value in unique_classes
    if value != keylogger_class
][0]


print(
    "\nClass mapping:"
)

print(
    f"  {benign_class} -> 0"
)

print(
    f"  {keylogger_class} -> 1"
)


y = (
    y_raw
    .apply(
        lambda value:
        1
        if value == keylogger_class
        else 0
    )
    .astype(int)
)


# ============================================================
# REMOVE CONSTANT FEATURES
# ============================================================

constant_features = [
    feature
    for feature in X.columns
    if X[feature].nunique(
        dropna=False
    ) <= 1
]


print("\n" + "=" * 75)
print("CONSTANT FEATURES")
print("=" * 75)


if constant_features:

    print(
        "\nRemoving:"
    )

    for feature in constant_features:

        print(
            "  -",
            feature
        )

    X.drop(
        columns=constant_features,
        inplace=True
    )

    available_features = [
        feature
        for feature in available_features
        if feature not in constant_features
    ]

else:

    print(
        "\nNo constant features."
    )


print(
    "\nRemaining features:",
    len(X.columns)
)


# ============================================================
# TRAIN / TEST
# ============================================================

print("\n" + "=" * 75)
print("TRAIN / TEST SPLIT")
print("=" * 75)


X_train_full, X_test, y_train_full, y_test = (
    train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )
)


print(
    "\nTraining:",
    len(X_train_full)
)

print(
    "Testing :",
    len(X_test)
)


# ============================================================
# TRAIN / VALIDATION
# ============================================================

X_train, X_validation, y_train, y_validation = (
    train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y_train_full
    )
)


print(
    "\nTraining subset:",
    len(X_train)
)

print(
    "Validation:",
    len(X_validation)
)


# ============================================================
# FISHER
# ============================================================

print("\n" + "=" * 75)
print("FISHER FEATURE SELECTION")
print("=" * 75)


fisher_df = calculate_fisher_scores(
    X_train,
    y_train
)


fisher_df.to_csv(
    FISHER_FILE,
    index=False
)


top_k = min(
    TOP_K,
    len(fisher_df)
)


selected_features = (
    fisher_df
    .head(top_k)
    ["Feature"]
    .tolist()
)


print(
    f"\nSelected {len(selected_features)} "
    "features:"
)


for index, feature in enumerate(
    selected_features,
    start=1
):

    score = fisher_df.loc[
        fisher_df["Feature"] == feature,
        "Fisher_Score"
    ].iloc[0]

    print(
        f"{index:02d}. "
        f"{feature:<40} "
        f"{score:.8f}"
    )


pd.DataFrame({
    "Feature": selected_features
}).to_csv(
    FEATURE_FILE,
    index=False
)


# ============================================================
# TEMPORARY SCALER
# ============================================================

temporary_scaler = MinMaxScaler()


X_train_selected = (
    X_train[
        selected_features
    ]
)


X_validation_selected = (
    X_validation[
        selected_features
    ]
)


X_train_scaled = (
    temporary_scaler
    .fit_transform(
        X_train_selected
    )
)


X_validation_scaled = (
    temporary_scaler
    .transform(
        X_validation_selected
    )
)


# ============================================================
# CLASS WEIGHT
# ============================================================

negative_count = int(
    np.sum(y_train == 0)
)

positive_count = int(
    np.sum(y_train == 1)
)


scale_pos_weight = (
    negative_count /
    positive_count
)


print(
    "\nClass weight:",
    round(
        scale_pos_weight,
        4
    )
)


# ============================================================
# XGBOOST PARAMETERS
# ============================================================

xgb_parameters = {

    "n_estimators": 700,

    "max_depth": 11,

    "learning_rate": 0.08,

    "subsample": 0.7,

    "colsample_bytree": 0.8,

    "min_child_weight": 5,

    "gamma": 0,

    "objective": "binary:logistic",

    "eval_metric": "logloss",

    "random_state": RANDOM_STATE,

    "n_jobs": -1,

    "tree_method": "hist",

    "scale_pos_weight":
        scale_pos_weight
}


# ============================================================
# VALIDATION MODEL
# ============================================================

print("\n" + "=" * 75)
print("TRAINING VALIDATION MODEL")
print("=" * 75)


validation_model = XGBClassifier(
    **xgb_parameters
)


validation_model.fit(
    X_train_scaled,
    y_train
)


# ============================================================
# THRESHOLD SEARCH
# ============================================================

print("\n" + "=" * 75)
print("THRESHOLD OPTIMIZATION")
print("=" * 75)


validation_probabilities = (
    validation_model
    .predict_proba(
        X_validation_scaled
    )[:, 1]
)


threshold_results = []


best_threshold = 0.50
best_f1 = -1
best_recall = -1


for threshold in np.arange(
    0.10,
    0.91,
    0.01
):

    predictions = (
        validation_probabilities
        >= threshold
    ).astype(int)


    accuracy_value = (
        accuracy_score(
            y_validation,
            predictions
        )
    )


    precision_value = (
        precision_score(
            y_validation,
            predictions,
            zero_division=0
        )
    )


    recall_value = (
        recall_score(
            y_validation,
            predictions,
            zero_division=0
        )
    )


    f1_value = (
        f1_score(
            y_validation,
            predictions,
            zero_division=0
        )
    )


    threshold_results.append({

        "Threshold":
            round(
                float(threshold),
                2
            ),

        "Accuracy":
            accuracy_value,

        "Precision":
            precision_value,

        "Recall":
            recall_value,

        "F1":
            f1_value
    })


    if (
        f1_value > best_f1
        or (
            abs(
                f1_value - best_f1
            ) < 1e-10
            and recall_value > best_recall
        )
    ):

        best_f1 = f1_value

        best_recall = recall_value

        best_threshold = (
            float(threshold)
        )


pd.DataFrame(
    threshold_results
).to_csv(
    THRESHOLD_RESULTS_FILE,
    index=False
)


print(
    "\nBest threshold:",
    round(
        best_threshold,
        2
    )
)


print(
    "Validation F1:",
    f"{best_f1 * 100:.2f}%"
)


print(
    "Validation recall:",
    f"{best_recall * 100:.2f}%"
)


# ============================================================
# FINAL SCALER
# ============================================================

print("\n" + "=" * 75)
print("FINAL MODEL")
print("=" * 75)


final_scaler = MinMaxScaler()


X_train_final = (
    X_train_full[
        selected_features
    ]
)


X_test_final = (
    X_test[
        selected_features
    ]
)


X_train_final_scaled = (
    final_scaler
    .fit_transform(
        X_train_final
    )
)


X_test_final_scaled = (
    final_scaler
    .transform(
        X_test_final
    )
)


# ============================================================
# FINAL MODEL
# ============================================================

print(
    "\nTraining final XGBoost..."
)


final_model = XGBClassifier(
    **xgb_parameters
)


final_model.fit(
    X_train_final_scaled,
    y_train_full
)


print(
    "Final model trained."
)


# ============================================================
# TEST
# ============================================================

print("\n" + "=" * 75)
print("FINAL TEST EVALUATION")
print("=" * 75)


test_probabilities = (
    final_model
    .predict_proba(
        X_test_final_scaled
    )[:, 1]
)


test_predictions = (
    test_probabilities
    >= best_threshold
).astype(int)


accuracy_value = (
    accuracy_score(
        y_test,
        test_predictions
    )
)


precision_value = (
    precision_score(
        y_test,
        test_predictions,
        zero_division=0
    )
)


recall_value = (
    recall_score(
        y_test,
        test_predictions,
        zero_division=0
    )
)


f1_value = (
    f1_score(
        y_test,
        test_predictions,
        zero_division=0
    )
)


roc_auc_value = (
    roc_auc_score(
        y_test,
        test_probabilities
    )
)


print(
    "\nFINAL PERFORMANCE"
)


print(
    f"Accuracy  : "
    f"{accuracy_value * 100:.2f}%"
)


print(
    f"Precision : "
    f"{precision_value * 100:.2f}%"
)


print(
    f"Recall    : "
    f"{recall_value * 100:.2f}%"
)


print(
    f"F1 Score  : "
    f"{f1_value * 100:.2f}%"
)


print(
    f"ROC-AUC   : "
    f"{roc_auc_value * 100:.2f}%"
)



print("\n" + "=" * 75)
print("CLASSIFICATION REPORT")
print("=" * 75)


print(
    classification_report(
        y_test,
        test_predictions,
        target_names=[
            benign_class,
            keylogger_class
        ],
        digits=4
    )
)



print("\n" + "=" * 75)
print("CONFUSION MATRIX")
print("=" * 75)


cm = confusion_matrix(
    y_test,
    test_predictions
)


print(cm)



print("SAVING MODEL")
print("=" * 75)


joblib.dump(
    final_model,
    MODEL_FILE
)


joblib.dump(
    final_scaler,
    SCALER_FILE
)


joblib.dump(
    best_threshold,
    THRESHOLD_FILE
)



selected_mapping = {}

for feature in selected_features:

    selected_mapping[
        feature
    ] = feature_mapping[
        feature
    ]


with open(
    MAPPING_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        selected_mapping,
        file,
        indent=4
    )




manifest = {

    "model_type":
        "Network-flow XGBoost",

    "dataset":
        DATASET_FILE,

    "class_column":
        str(class_column),

    "benign_class":
        benign_class,

    "keylogger_class":
        keylogger_class,

    "selected_features":
        selected_features,

    "selected_feature_count":
        len(selected_features),

    "feature_mapping":
        selected_mapping,

    "threshold":
        best_threshold,

    "test_metrics": {

        "accuracy":
            float(
                accuracy_value
            ),

        "precision":
            float(
                precision_value
            ),

        "recall":
            float(
                recall_value
            ),

        "f1":
            float(
                f1_value
            ),

        "roc_auc":
            float(
                roc_auc_value
            )
    },

    "xgboost_parameters":
        xgb_parameters
}


with open(
    MANIFEST_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        manifest,
        file,
        indent=4
    )

print("\n" + "=" * 75)
print("TRAINING COMPLETE")
print("=" * 75)


print("\nCreated:")

print(
    "  ",
    MODEL_FILE
)

print(
    "  ",
    SCALER_FILE
)

print(
    "  ",
    FEATURE_FILE
)

print(
    "  ",
    FISHER_FILE
)

print(
    "  ",
    THRESHOLD_FILE
)

print(
    "  ",
    MAPPING_FILE
)

print(
    "  ",
    MANIFEST_FILE
)

print(
    "  ",
    THRESHOLD_RESULTS_FILE
)


print(
    "\nExisting xgboost_model.pkl "
    "was NOT modified."
)


print("\nNext step:")
print(
    "Build the live network feature "
    "extractor using network_feature_mapping.json."
)


print("=" * 75)