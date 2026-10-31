
import pandas as pd
from analyzer.repeated_evaluator import (
    evaluate_repair_strategies_repeated,
)

df = pd.read_csv("sample_dataset_500.csv")

result = evaluate_repair_strategies_repeated(
    dataframe=df,
    target_column="churn",
    repeats=5,
)

print("\nEvaluation status:", result.get("success"))
print("Successful runs:", result.get("successful_runs"))
print("Failed runs:", result.get("failed_runs"))

print("\nReturned result keys:")
print(list(result.keys()))

print("\nFull evaluation result:")
print(result)
