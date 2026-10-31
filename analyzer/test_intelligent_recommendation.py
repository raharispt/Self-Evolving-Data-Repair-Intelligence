
from pathlib import Path
import pandas as pd

from analyzer.intelligent_recommendation import generate_recommendation


BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "sample_dataset_500.csv"


def main():
    if not DATASET_PATH.exists():
        print("ERROR: sample_dataset.csv was not found.")
        print("Expected location:", DATASET_PATH)
        return

    dataframe = pd.read_csv(DATASET_PATH)

    print("\n========== DATASET ANALYSIS ==========")

    result = generate_recommendation(dataframe)

    analysis = result["dataset_analysis"]

    print("Rows:", analysis["rows"])
    print("Columns:", analysis["columns"])
    print("Missing values:", analysis["missing_values"])
    print("Duplicate rows:", analysis["duplicate_rows"])
    print("Potential outliers:", analysis["total_outliers"])

    print("\n========== STRATEGY COMPARISON ==========")

    for item in result["strategy_results"]:
        print("\nStrategy:", item["strategy_name"])
        print("Status:", item["status"])
        print("Quality Score:", item["quality_score"])
        print("Remaining Missing:", item["remaining_missing"])
        print("Remaining Duplicates:", item["remaining_duplicates"])
        print("Remaining Outliers:", item["remaining_outliers"])

        if item["error"]:
            print("Error:", item["error"])

    print("\n========== FINAL RECOMMENDATION ==========")

    recommended = result["recommended_strategy"]

    if recommended:
        print("Recommended Strategy:", recommended["strategy_name"])
        print("Quality Score:", recommended["quality_score"])
        print("Reason:", result["recommendation_reason"])
        print("Recommendation Type:", result["recommendation_type"])
    else:
        print(result["recommendation_reason"])


if __name__ == "__main__":
    main()
