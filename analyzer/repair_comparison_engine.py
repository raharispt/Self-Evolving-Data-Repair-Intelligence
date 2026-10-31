
import pandas as pd

from .repair_engine import REPAIR_STRATEGIES, repair_dataset


def _dataset_metrics(dataframe):
    """Calculate comparable data-quality metrics for a dataset."""

    missing_by_column = dataframe.isna().sum()

    return {
        "row_count": int(len(dataframe)),
        "column_count": int(len(dataframe.columns)),
        "missing_values": int(missing_by_column.sum()),
        "columns_with_missing_values": int(
            (missing_by_column > 0).sum()
        ),
        "missing_percentage": (
            round(
                float(dataframe.isna().sum().sum())
                / (len(dataframe) * len(dataframe.columns))
                * 100,
                2,
            )
            if len(dataframe) > 0 and len(dataframe.columns) > 0
            else 0.0
        ),
        "duplicate_rows": int(dataframe.duplicated().sum()),
        "constant_columns": int(
            sum(dataframe[column].nunique(dropna=False) <= 1
                for column in dataframe.columns)
        ),
        "infinite_values": int(
            sum(
                int(
                    (
                        pd.to_numeric(dataframe[column], errors="coerce")
                        .isin([float("inf"), float("-inf")])
                    ).sum()
                )
                for column in dataframe.select_dtypes(
                    include=["number"]
                ).columns
            )
        ),
    }


def compare_repair_strategies(dataframe):
    """
    Apply each repair strategy to a separate copy of the original dataset.

    The best strategy is selected using data-quality metrics. This is
    a heuristic recommendation, not a measured ML accuracy improvement.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("The input must be a pandas DataFrame.")

    if dataframe.empty:
        raise ValueError("The dataset contains no rows to compare.")

    if len(dataframe.columns) == 0:
        raise ValueError("The dataset contains no columns to compare.")

    original_metrics = _dataset_metrics(dataframe)
    results = []

    for strategy_key, strategy_label in REPAIR_STRATEGIES.items():
        try:
            repaired_dataframe, repair_report = repair_dataset(
                dataframe.copy(deep=True),
                strategy_key,
            )

            if not isinstance(repaired_dataframe, pd.DataFrame):
                raise TypeError(
                    "The repair strategy did not return a DataFrame."
                )

            repaired_metrics = _dataset_metrics(repaired_dataframe)

            missing_reduction = (
                original_metrics["missing_values"]
                - repaired_metrics["missing_values"]
            )

            duplicate_reduction = (
                original_metrics["duplicate_rows"]
                - repaired_metrics["duplicate_rows"]
            )

            results.append({
                "strategy": strategy_key,
                "strategy_label": strategy_label,
                "success": True,
                "original_rows": original_metrics["row_count"],
                "repaired_rows": repaired_metrics["row_count"],
                "original_missing": original_metrics["missing_values"],
                "repaired_missing": repaired_metrics["missing_values"],
                "missing_reduction": int(missing_reduction),
                "original_duplicates": original_metrics["duplicate_rows"],
                "repaired_duplicates": repaired_metrics["duplicate_rows"],
                "duplicate_reduction": int(duplicate_reduction),
                "original_missing_percentage": (
                    original_metrics["missing_percentage"]
                ),
                "repaired_missing_percentage": (
                    repaired_metrics["missing_percentage"]
                ),
                "original_constant_columns": (
                    original_metrics["constant_columns"]
                ),
                "repaired_constant_columns": (
                    repaired_metrics["constant_columns"]
                ),
                "original_infinite_values": (
                    original_metrics["infinite_values"]
                ),
                "repaired_infinite_values": (
                    repaired_metrics["infinite_values"]
                ),
                "report": (
                    repair_report
                    if isinstance(repair_report, dict)
                    else {}
                ),
                "error": "",
            })

        except Exception as exc:
            results.append({
                "strategy": strategy_key,
                "strategy_label": strategy_label,
                "success": False,
                "original_rows": original_metrics["row_count"],
                "repaired_rows": None,
                "original_missing": original_metrics["missing_values"],
                "repaired_missing": None,
                "missing_reduction": None,
                "original_duplicates": original_metrics["duplicate_rows"],
                "repaired_duplicates": None,
                "duplicate_reduction": None,
                "original_missing_percentage": (
                    original_metrics["missing_percentage"]
                ),
                "repaired_missing_percentage": None,
                "original_constant_columns": (
                    original_metrics["constant_columns"]
                ),
                "repaired_constant_columns": None,
                "original_infinite_values": (
                    original_metrics["infinite_values"]
                ),
                "repaired_infinite_values": None,
                "report": {},
                "error": str(exc),
            })

    successful_results = [
        result for result in results if result["success"]
    ]

    # Prefer fewer missing values and duplicates. When tied, prefer
    # fewer infinite values and fewer constant columns.
    # This remains a heuristic, not proof of greater predictive accuracy.
    best_strategy = None

    if successful_results:
        best_strategy = min(
            successful_results,
            key=lambda result: (
                result["repaired_missing"],
                result["repaired_duplicates"],
                result["repaired_infinite_values"],
                result["repaired_constant_columns"],
            ),
        )

    return {
        "original_metrics": original_metrics,
        "results": results,
        "successful_count": len(successful_results),
        "failed_count": len(results) - len(successful_results),
        "best_strategy": best_strategy,
    }
