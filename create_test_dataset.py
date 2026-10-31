
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 500

age = rng.integers(18, 71, size=n)
income = rng.integers(18000, 120001, size=n)
score = rng.integers(30, 101, size=n)
visits = rng.integers(0, 16, size=n)

# Generate a probabilistic target from several features.
# The relationship is deliberately imperfect.
logit = (
    -1.0
    + 0.035 * (age - 40)
    - 0.000025 * (income - 50000)
    - 0.035 * (score - 65)
    - 0.12 * (visits - 5)
)
probability = 1 / (1 + np.exp(-logit))
churn = np.where(rng.random(n) < probability, "Yes", "No")

df = pd.DataFrame({
    "customer_id": np.arange(1001, 1001 + n),
    "age": age,
    "income": income,
    "score": score,
    "visits_last_month": visits,
    "churn": churn,
})

# Introduce controlled data-quality problems.
for column in ["age", "income", "score"]:
    missing_indices = rng.choice(df.index, size=15, replace=False)
    df.loc[missing_indices, column] = np.nan

# Add a few extreme values to test outlier handling.
outlier_indices = rng.choice(df.index, size=5, replace=False)
df.loc[outlier_indices, "age"] = 120

# Save the dataset.
df.to_csv("sample_dataset_500.csv", index=False)

print("Dataset created: sample_dataset_500.csv")
print("Shape:", df.shape)
print("\nChurn distribution:")
print(df["churn"].value_counts())
print("\nMissing values:")
print(df.isna().sum())
print("\nFirst five rows:")
print(df.head())
