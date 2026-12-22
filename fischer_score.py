import pandas as pd
import numpy as np
import joblib


# ============================================================
# CONFIGURATION
# ============================================================

TRAIN_FILE = "preprocessed_train.csv"

print("=" * 70)
print("FISHER SCORE FEATURE SELECTION")
print("=" * 70)


# ============================================================
# 1. LOAD DATA
# ============================================================

print(
    "\nLoading preprocessed training data..."
)

train_df = pd.read_csv(
    TRAIN_FILE
)

print(
    "Training data shape:",
    train_df.shape
)


# ============================================================
# 2. SEPARATE FEATURES / TARGET
# ============================================================

if "Class" not in train_df.columns:

    raise ValueError(
        "ERROR: 'Class' column not found."
    )


X = train_df.drop(
    columns=["Class"]
)

y = train_df["Class"]


print(
    "Number of features:",
    X.shape[1]
)


# ============================================================
# 3. CLEAN VALUES
# ============================================================

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

X = X.fillna(0)


# ============================================================
# 4. FISHER SCORE
# ============================================================

def calculate_fisher_scores(X, y):

    scores = []

    classes = np.unique(y)

    for feature in X.columns:

        feature_data = X[feature]

        overall_mean = (
            feature_data.mean()
        )

        numerator = 0.0
        denominator = 0.0

        for class_value in classes:

            class_data = feature_data[
                y == class_value
            ]

            n_class = len(
                class_data
            )

            if n_class == 0:
                continue

            class_mean = (
                class_data.mean()
            )

            class_variance = (
                class_data.var(
                    ddof=1
                )
            )

            if pd.isna(
                class_variance
            ):

                class_variance = 0.0


            # Between-class variance
            numerator += (

                n_class *

                (
                    class_mean -
                    overall_mean
                ) ** 2

            )


            # Within-class variance
            denominator += (

                n_class *

                class_variance

            )


        if denominator == 0:

            score = 0.0

        else:

            score = (
                numerator /
                denominator
            )


        if not np.isfinite(score):

            score = 0.0


        scores.append(score)


    return scores


# ============================================================
# 5. CALCULATE
# ============================================================

print(
    "\nCalculating Fisher Scores..."
)

scores = calculate_fisher_scores(
    X,
    y
)


# ============================================================
# 6. CREATE TABLE
# ============================================================

fisher_df = pd.DataFrame({

    "Feature":
        X.columns,

    "Fisher_Score":
        scores
})


fisher_df = fisher_df.sort_values(

    by="Fisher_Score",

    ascending=False

).reset_index(
    drop=True
)


fisher_df.insert(
    0,
    "Rank",
    range(
        1,
        len(fisher_df) + 1
    )
)


# ============================================================
# 7. DISPLAY TOP FEATURES
# ============================================================

print(
    "\n" + "=" * 50
)

print(
    "TOP FISHER FEATURES"
)

print(
    "=" * 50
)


display_count = min(
    20,
    len(fisher_df)
)


for i in range(
    display_count
):

    feature = fisher_df.loc[
        i,
        "Feature"
    ]

    score = fisher_df.loc[
        i,
        "Fisher_Score"
    ]

    print(
        f"{i + 1:02d}. "
        f"{feature:<40} "
        f"Score: {score:.6f}"
    )


# ============================================================
# 8. SAVE ALL SCORES
# ============================================================

fisher_df.to_csv(
    "fisher_scores.csv",
    index=False
)


# ============================================================
# 9. FEATURE COUNTS
# ============================================================

available_features = len(
    fisher_df
)


candidate_k_values = [
    10,
    20,
    30,
    40,
    47,
    50,
    60,
    70,
    80
]


candidate_k_values = [

    k

    for k in candidate_k_values

    if k <= available_features

]


print(
    "\nCandidate feature counts:"
)

print(
    candidate_k_values
)


# ============================================================
# 10. SAVE FEATURE LISTS
# ============================================================

for k in candidate_k_values:

    selected_features = (
        fisher_df
        .head(k)
        ["Feature"]
        .tolist()
    )


    output_file = (
        f"selected_features_{k}.csv"
    )


    pd.DataFrame({

        "Feature":
            selected_features

    }).to_csv(

        output_file,

        index=False
    )


    print(
        f"Saved top {k}: "
        f"{output_file}"
    )


# ============================================================
# 11. DEFAULT FEATURE SET
# ============================================================

# 47 remains the reference selection.
# XGBoost will determine the best K.

if 47 in candidate_k_values:

    default_k = 47

else:

    default_k = (
        candidate_k_values[-1]
    )


selected_features = (
    fisher_df
    .head(default_k)
    ["Feature"]
    .tolist()
)


pd.DataFrame({

    "Feature":
        selected_features

}).to_csv(

    "selected_features.csv",

    index=False
)


# ============================================================
# 12. SAVE INFORMATION
# ============================================================

feature_selection_info = {

    "total_features":
        len(fisher_df),

    "candidate_k_values":
        candidate_k_values,

    "default_k":
        default_k
}


joblib.dump(

    feature_selection_info,

    "feature_selection_info.pkl"
)


# ============================================================
# 13. FINAL OUTPUT
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "FISHER FEATURE SELECTION COMPLETED"
)

print(
    "=" * 70
)

print(
    f"\nTotal features analyzed: "
    f"{len(fisher_df)}"
)

print(
    f"Default feature set: "
    f"{default_k}"
)

print(
    "\nGenerated files:"
)

print(
    "  fisher_scores.csv"
)

print(
    "  selected_features.csv"
)

for k in candidate_k_values:

    print(
        f"  selected_features_{k}.csv"
    )

print(
    "  feature_selection_info.pkl"
)

print(
    "\nNext step:"
)

print(
    "Run xgboost_model.py"
)

print(
    "=" * 70
)