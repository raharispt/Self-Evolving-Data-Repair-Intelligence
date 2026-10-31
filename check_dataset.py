
from pathlib import Path
import pandas as pd

# Folder containing datasets uploaded through your Django project
DATA_FOLDER = Path("media/ml_evaluation_uploads")

TARGET_COLUMN = "churn"

# Find CSV files and select the most recently modified one
csv_files = list(DATA_FOLDER.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError(
        f"No CSV files found in: {DATA_FOLDER.resolve()}"
    )

FILE_PATH = max(csv_files, key=lambda path: path.stat().st_mtime)

print("Dataset selected:", FILE_PATH.resolve())

df = pd.read_csv(FILE_PATH)

print("\n========== DATASET OVERVIEW ==========")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print("\nFull dataset:")
print(df.to_string(index=False))

print("\n========== MISSING VALUES ==========")
print(df.isna().sum())

print("\n========== DUPLICATE ROWS ==========")
print("Duplicate rows:", df.duplicated().sum())

if TARGET_COLUMN not in df.columns:
    raise ValueError(
        f"Target '{TARGET_COLUMN}' not found. "
        f"Available columns: {df.columns.tolist()}"
    )

print("\n========== TARGET DISTRIBUTION ==========")
print(df[TARGET_COLUMN].value_counts(dropna=False))

print("\n========== POSSIBLE TARGET LEAKAGE ==========")

target = df[TARGET_COLUMN]

for column in df.columns:
    if column == TARGET_COLUMN:
        continue

    feature = df[column]

    if feature.equals(target):
        print(f"WARNING: '{column}' exactly matches the target.")
        continue

    paired = pd.DataFrame({
        "feature": feature,
        "target": target
    }).dropna()

    if paired.empty or paired["feature"].nunique() <= 1:
        continue

    mapping_counts = (
        paired.groupby("feature", dropna=False)["target"].nunique()
    )

    if (mapping_counts <= 1).all():
        print(
            f"REVIEW: '{column}' may map to the target. "
            "Investigate whether this is legitimate."
        )

print("\n========== NUMERIC CORRELATIONS ==========")
numeric_df = df.select_dtypes(include="number")

if TARGET_COLUMN in numeric_df.columns:
    print(
        numeric_df.corr(numeric_only=True)[TARGET_COLUMN]
        .sort_values(ascending=False)
    )
else:
    print("Target is non-numeric; numeric correlation is not applicable.")

print("\nDiagnostic complete. Review warnings manually.")
