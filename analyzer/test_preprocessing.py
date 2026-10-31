
import pandas as pd

from dataset_preprocessing import preprocess_dataframe


# Sample dataset for testing
data = {
    "customer_id": [1001, 1002, 1003, 1004, 1005, 1006],
    "age": [25, 30, 35, 35, 120, None],
    "income": [30000, None, 50000, 50000, 45000, 32000],
    "score": [70, 85, 90, 90, 65, None],
    "visits_last_month": [2, 4, 5, 5, 1, 3],
    "churn": ["No", "No", "Yes", "Yes", "No", "No"]
}

df = pd.DataFrame(data)

print("\n========== ORIGINAL DATASET ==========")
print(df)

# Run preprocessing
cleaned_df, report = preprocess_dataframe(df)

print("\n========== CLEANED DATASET ==========")
print(cleaned_df)

print("\n========== PREPROCESSING REPORT ==========")

for key, value in report.items():
    print(f"\n{key}: {value}")

print("\n========== TEST COMPLETED ==========")
