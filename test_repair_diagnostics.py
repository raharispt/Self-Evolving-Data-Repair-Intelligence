
import pandas as pd
from sklearn.model_selection import train_test_split
from analyzer.ml_evaluator import _prepare_feature_splits

# Load the dataset
df = pd.read_csv("sample_dataset_500.csv")

# Separate the target and exclude the identifier
y = df["churn"]
X = df.drop(columns=["churn", "customer_id"], errors="ignore")

# Create one consistent train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

strategies = [
    "original",
    "mean",
    "median",
    "mode",
    "outlier",
    "duplicates",
    "combined",
]

missing_before = int(X_train.isna().sum().sum())

print("Dataset shape:", df.shape)
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Training missing values before repair:", missing_before)

for strategy in strategies:
    train_fixed, test_fixed = _prepare_feature_splits(
        X_train, X_test, strategy
    )

    # Compare original and repaired values for rows retained
    common_columns = [
        col for col in X_train.columns
        if col in train_fixed.columns
    ]

    original_aligned = X_train.loc[
        train_fixed.index, common_columns
    ]
    repaired_aligned = train_fixed[common_columns]

    changed_values = (
        original_aligned.ne(repaired_aligned)
        & original_aligned.notna()
        & repaired_aligned.notna()
    )

    changed_missing_status = (
        original_aligned.isna() != repaired_aligned.isna()
    )

    changed_cells = int(
        changed_values.sum().sum()
        + changed_missing_status.sum().sum()
    )

    print("\nStrategy:", strategy)
    print("Training rows after repair:", len(train_fixed))
    print(
        "Training missing values after repair:",
        int(train_fixed.isna().sum().sum()),
    )
    print("Changed feature cells:", changed_cells)
    print(
        "Testing rows preserved:",
        len(test_fixed) == len(X_test),
    )
