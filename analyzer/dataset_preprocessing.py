
import pandas as pd
import numpy as np


def preprocess_dataframe(df):
    """
    Preprocess a dataset by:
    1. Detecting missing values.
    2. Filling missing numerical values with the median.
    3. Filling missing categorical values with the mode.
    4. Removing exact duplicate rows.
    5. Detecting numerical outliers using IQR.

    Outliers are reported but not automatically removed.
    """

    if df is None or df.empty:
        raise ValueError("The uploaded dataset is empty.")

    cleaned_df = df.copy()

    # Original dataset statistics
    original_rows = len(cleaned_df)
    original_columns = len(cleaned_df.columns)
    original_missing = int(cleaned_df.isna().sum().sum())
    original_duplicates = int(cleaned_df.duplicated().sum())

    missing_details = {}
    imputation_details = {}

    # 1. Missing-value detection and handling
    for column in cleaned_df.columns:

        missing_count = int(cleaned_df[column].isna().sum())

        if missing_count > 0:

            missing_details[column] = missing_count

            if pd.api.types.is_numeric_dtype(cleaned_df[column]):

                median_value = cleaned_df[column].median()

                if pd.notna(median_value):
                    cleaned_df[column] = cleaned_df[column].fillna(
                        median_value
                    )
                    imputation_details[column] = {
                        "method": "Median",
                        "value": float(median_value)
                    }

            else:

                mode_values = cleaned_df[column].mode(dropna=True)

                if not mode_values.empty:
                    mode_value = mode_values.iloc[0]

                    cleaned_df[column] = cleaned_df[column].fillna(
                        mode_value
                    )

                    imputation_details[column] = {
                        "method": "Mode",
                        "value": str(mode_value)
                    }
                else:
                    cleaned_df[column] = cleaned_df[column].fillna(
                        "Unknown"
                    )

                    imputation_details[column] = {
                        "method": "Unknown fallback",
                        "value": "Unknown"
                    }

    # 2. Exact duplicate-row detection and removal
    duplicates_removed = int(cleaned_df.duplicated().sum())

    cleaned_df = cleaned_df.drop_duplicates().copy()

    # 3. Numerical outlier detection using IQR
    outlier_details = {}

    numerical_columns = cleaned_df.select_dtypes(
        include=[np.number]
    ).columns

    for column in numerical_columns:

        values = cleaned_df[column].dropna()

        if len(values) < 4:
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)

        iqr = q3 - q1

        lower_limit = q1 - (1.5 * iqr)
        upper_limit = q3 + (1.5 * iqr)

        outlier_mask = (
            (cleaned_df[column] < lower_limit) |
            (cleaned_df[column] > upper_limit)
        )

        outlier_count = int(outlier_mask.sum())

        if outlier_count > 0:

            outlier_details[column] = {
                "count": outlier_count,
                "lower_limit": float(lower_limit),
                "upper_limit": float(upper_limit),
                "outlier_values": [
                    float(value)
                    for value in cleaned_df.loc[
                        outlier_mask, column
                    ].tolist()
                ]
            }

    # 4. Final dataset statistics
    final_rows = len(cleaned_df)
    final_missing = int(cleaned_df.isna().sum().sum())
    final_duplicates = int(cleaned_df.duplicated().sum())

    report = {
        "original_rows": original_rows,
        "original_columns": original_columns,
        "original_missing_values": original_missing,
        "original_duplicate_rows": original_duplicates,
        "missing_values_handled": original_missing - final_missing,
        "missing_details": missing_details,
        "imputation_details": imputation_details,
        "duplicates_removed": duplicates_removed,
        "final_rows": final_rows,
        "final_columns": len(cleaned_df.columns),
        "final_missing_values": final_missing,
        "final_duplicate_rows": final_duplicates,
        "outlier_details": outlier_details,
        "numerical_columns": list(
            cleaned_df.select_dtypes(include=[np.number]).columns
        ),
        "categorical_columns": list(
            cleaned_df.select_dtypes(
                include=["object", "category", "string"]
            ).columns
        ),
    }

    return cleaned_df, report
