
import pandas as pd

from analyzer.repeated_evaluator import (
    evaluate_repair_strategies_repeated,
)

DATASET_PATH = "sample_dataset_500.csv"
TARGET_COLUMN = "churn"

print("Loading dataset...")

df = pd.read_csv(DATASET_PATH)

print("Dataset shape:", df.shape)
print("Target column:", TARGET_COLUMN)

print("\nStarting repeated evaluation with 3 repetitions...")

result = evaluate_repair_strategies_repeated(
    dataframe=df,
    target_column=TARGET_COLUMN,
    repeats=20,
)

print("\n========== EVALUATION RESULTS ==========")
print("Evaluation task:", result.get("task"))
print("Evaluation status:", result.get("success"))
print("Successful runs:", result.get("successful_count"))
print("Failed runs:", result.get("failed_count"))
print("Repetitions:", result.get("repeats"))

print("\nBest strategy:")

best = result.get("best_result")

if best:
    print(best.get("strategy_label"))
    print("Weighted F1:", best.get("f1_mean"))
else:
    print("No successful strategy found.")

print("\nStrategy summary:")

for item in result.get("summary", []):
    print(
        item.get("strategy_label"),
        "| Successful:", item.get("successful_runs"),
        "| Failed:", item.get("failed_runs"),
        "| F1:", item.get("f1_mean"),
    )

print("\n========================================")
