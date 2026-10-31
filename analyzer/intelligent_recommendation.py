
import numpy as np
import pandas as pd

from .repair_engine import repair_dataset, REPAIR_STRATEGIES


def analyze_dataset_quality(dataframe):
    """
    Analyze the original dataset and identify common data quality issues.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame.")

    if dataframe.empty:
        raise ValueError("Dataset is empty.")

    total_cells = int(dataframe.shape[0] * dataframe.shape[1])

    missing_values = int(dataframe.isna().sum().sum())
    duplicate_rows = int(dataframe.duplicated().sum())

    numeric_columns = dataframe.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = dataframe.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    outlier_details = {}

    for column in numeric_columns:
        values = pd.to_numeric(
            dataframe[column], errors="coerce"
        ).dropna()

        if len(values) < 4:
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        if not np.isfinite(iqr) or iqr <= 0:
            continue

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        count = int(
            ((values < lower) | (values > upper)).sum()
        )

        if count > 0:
            outlier_details[column] = count

    missing_by_column = {
        column: int(count)
        for column, count in dataframe.isna().sum().items()
        if count > 0
    }

    return {
        "rows": int(dataframe.shape[0]),
        "columns": int(dataframe.shape[1]),
        "total_cells": total_cells,
        "missing_values": missing_values,
        "missing_percentage": round(
            missing_values / total_cells * 100, 2
        ) if total_cells else 0,
        "duplicate_rows": duplicate_rows,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "outlier_details": outlier_details,
        "total_outliers": int(sum(outlier_details.values())),
        "missing_by_column": missing_by_column,
    }


def evaluate_repair_strategies(dataframe):
    """
    Run every available repair strategy on an independent copy.
    """

    quality = analyze_dataset_quality(dataframe)

    results = []

    for strategy_key, strategy_name in REPAIR_STRATEGIES.items():

        try:
            repaired, repair_report = repair_dataset(
                dataframe.copy(deep=True),
                strategy_key
            )

            remaining_missing = int(
                repaired.isna().sum().sum()
            )

            remaining_duplicates = int(
                repaired.duplicated().sum()
            )

            # Recalculate outliers after repair.
            repaired_quality = analyze_dataset_quality(repaired)

            remaining_outliers = repaired_quality["total_outliers"]

            # Lower defect counts produce a higher quality score.
            missing_score = (
                100 * (1 - remaining_missing / quality["total_cells"])
                if quality["total_cells"] else 100
            )

            duplicate_score = (
                100 * (1 - remaining_duplicates / max(len(repaired), 1))
            )

            outlier_score = (
                100 * (
                    1 - remaining_outliers /
                    max(quality["total_cells"], 1)
                )
            )

            # Weighted transparent scoring.
            quality_score = (
                missing_score * 0.40
                + duplicate_score * 0.20
                + outlier_score * 0.40
            )

            results.append({
                "strategy_key": strategy_key,
                "strategy_name": strategy_name,
                "status": "Success",
                "quality_score": round(
                    max(0, min(100, quality_score)), 2
                ),
                "remaining_missing": remaining_missing,
                "remaining_duplicates": remaining_duplicates,
                "remaining_outliers": remaining_outliers,
                "rows_after_repair": int(len(repaired)),
                "repair_report": repair_report,
                "error": None,
            })

        except Exception as error:
            results.append({
                "strategy_key": strategy_key,
                "strategy_name": strategy_name,
                "status": "Failed",
                "quality_score": 0,
                "remaining_missing": None,
                "remaining_duplicates": None,
                "remaining_outliers": None,
                "rows_after_repair": None,
                "repair_report": {},
                "error": str(error),
            })

    return results


def generate_recommendation(dataframe):
    """
    Recommend the highest-scoring successful repair strategy.

    This is a rule-based recommendation, not a trained ML model.
    """

    quality = analyze_dataset_quality(dataframe)

    results = evaluate_repair_strategies(dataframe)

    successful_results = [
        result for result in results
        if result["status"] == "Success"
    ]

    if not successful_results:
        return {
            "dataset_analysis": quality,
            "strategy_results": results,
            "recommended_strategy": None,
            "recommendation_reason": (
                "No repair strategy completed successfully."
            ),
        }

    ranked_results = sorted(
        successful_results,
        key=lambda item: item["quality_score"],
        reverse=True
    )

    best = ranked_results[0]

    reason_parts = []

    if quality["missing_values"] > 0:
        reason_parts.append(
            f"Original dataset contains {quality['missing_values']} "
            "missing values."
        )

    if quality["duplicate_rows"] > 0:
        reason_parts.append(
            f"Original dataset contains {quality['duplicate_rows']} "
            "duplicate rows."
        )

    if quality["total_outliers"] > 0:
        reason_parts.append(
            f"Potential outliers were detected in "
            f"{len(quality['outlier_details'])} numeric column(s)."
        )

    reason_parts.append(
        f"{best['strategy_name']} achieved the highest calculated "
        f"quality score of {best['quality_score']}%."
    )

    return {
        "dataset_analysis": quality,
        "strategy_results": results,
        "ranked_results": ranked_results,
        "recommended_strategy": best,
        "recommendation_reason": " ".join(reason_parts),
        "recommendation_type": "Rule-based scoring",
        "score_note": (
            "The score uses missing-value, duplicate-row, and "
            "IQR-outlier counts. It does not measure predictive "
            "accuracy or prove that repaired values are correct."
        ),
    }
