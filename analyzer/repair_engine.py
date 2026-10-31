
import numpy as np
import pandas as pd


REPAIR_STRATEGIES = {
    "mean": "Mean Imputation",
    "median": "Median Imputation",
    "mode": "Mode Imputation",
    "outlier": "Outlier Treatment (IQR)",
    "duplicates": "Duplicate Removal",
    "combined": "Combined Repair",
}


def repair_dataset(dataframe, strategy):
    """
    Repair a copy of a dataset using the selected baseline strategy.

    Returns:
        repaired_dataframe: A repaired copy of the input.
        report: A dictionary containing repair statistics.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise ValueError("The input must be a pandas DataFrame.")

    if dataframe.empty:
        raise ValueError("The dataset contains no rows to repair.")

    if strategy not in REPAIR_STRATEGIES:
        raise ValueError("Please select a valid repair strategy.")

    original = dataframe.copy(deep=True)
    repaired = dataframe.copy(deep=True)

    report = {
        "strategy": REPAIR_STRATEGIES[strategy],
        "original_rows": int(len(original)),
        "original_columns": int(len(original.columns)),
        "original_missing": int(original.isna().sum().sum()),
        "original_duplicates": int(original.duplicated().sum()),
        "filled_missing": 0,
        "outlier_values_capped": 0,
        "duplicates_removed": 0,
    }

    if strategy == "mean":
        _impute_missing(repaired, method="mean")

    elif strategy == "median":
        _impute_missing(repaired, method="median")

    elif strategy == "mode":
        _impute_missing(repaired, method="mode")

    elif strategy == "outlier":
        report["outlier_values_capped"] = _treat_outliers(repaired)

    elif strategy == "duplicates":
        before = len(repaired)
        repaired = repaired.drop_duplicates().reset_index(drop=True)
        report["duplicates_removed"] = int(before - len(repaired))

    elif strategy == "combined":
        _impute_missing(repaired, method="median")
        report["outlier_values_capped"] = _treat_outliers(repaired)

        before = len(repaired)
        repaired = repaired.drop_duplicates().reset_index(drop=True)
        report["duplicates_removed"] = int(before - len(repaired))

    report["filled_missing"] = max(
        0,
        report["original_missing"] - int(repaired.isna().sum().sum()),
    )
    report["final_rows"] = int(len(repaired))
    report["final_columns"] = int(len(repaired.columns))
    report["final_missing"] = int(repaired.isna().sum().sum())
    report["final_duplicates"] = int(repaired.duplicated().sum())

    return repaired, report


def _impute_missing(dataframe, method):
    """Fill missing values using a selected column-wise statistic."""

    for column in dataframe.columns:
        series = dataframe[column]

        if not series.isna().any():
            continue

        non_missing = series.dropna()

        # A column containing only missing values has no statistic to use.
        if non_missing.empty:
            continue

        if method == "mean":
            numeric = pd.to_numeric(series, errors="coerce")

            # Mean imputation applies only to numeric columns.
            if numeric.notna().sum() == non_missing.shape[0]:
                fill_value = numeric.mean()
                if pd.notna(fill_value):
                    dataframe[column] = numeric.fillna(float(fill_value))
            else:
                _fill_with_mode(dataframe, column)

        elif method == "median":
            numeric = pd.to_numeric(series, errors="coerce")

            if numeric.notna().sum() == non_missing.shape[0]:
                fill_value = numeric.median()
                if pd.notna(fill_value):
                    dataframe[column] = numeric.fillna(float(fill_value))
            else:
                _fill_with_mode(dataframe, column)

        elif method == "mode":
            _fill_with_mode(dataframe, column)


def _fill_with_mode(dataframe, column):
    """Fill missing values using the first most-frequent observed value."""

    modes = dataframe[column].mode(dropna=True)

    if not modes.empty:
        dataframe[column] = dataframe[column].fillna(modes.iloc[0])


def _treat_outliers(dataframe):
    """
    Cap numeric outliers at the IQR lower and upper fences.

    This method changes extreme values rather than deleting rows.
    """

    capped_count = 0
    numeric_columns = dataframe.select_dtypes(
        include=["number"]
    ).columns.tolist()

    for column in numeric_columns:
        values = pd.to_numeric(dataframe[column], errors="coerce")
        valid = values.dropna()

        if len(valid) < 4:
            continue

        q1 = valid.quantile(0.25)
        q3 = valid.quantile(0.75)
        iqr = q3 - q1

        if not np.isfinite(iqr) or iqr <= 0:
            continue

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outlier_mask = (
            values.notna()
            & ((values < lower_bound) | (values > upper_bound))
        )

        capped_count += int(outlier_mask.sum())

        dataframe[column] = values.clip(
            lower=lower_bound,
            upper=upper_bound,
        )

    return capped_count
