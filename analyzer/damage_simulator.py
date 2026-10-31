
import numpy as np
import pandas as pd


SUPPORTED_DAMAGE_TYPES = {
    "missing": "Missing Values",
    "numeric_noise": "Numeric Noise",
    "duplicate": "Duplicate Rows",
    "categorical_noise": "Categorical Noise",
}


def simulate_damage(dataframe, damage_type, damage_rate):
    """Return a damaged copy of a dataset without changing the original."""

    if dataframe.empty:
        raise ValueError("The dataset contains no rows to damage.")

    if damage_type not in SUPPORTED_DAMAGE_TYPES:
        raise ValueError("Please select a supported damage type.")

    if not 1 <= damage_rate <= 50:
        raise ValueError("Damage rate must be between 1% and 50%.")

    rng = np.random.default_rng()

    damaged = dataframe.copy(deep=True)

    if damage_type == "missing":
        _simulate_missing_values(damaged, damage_rate, rng)

    elif damage_type == "numeric_noise":
        _simulate_numeric_noise(damaged, damage_rate, rng)

    elif damage_type == "duplicate":
        damaged = _simulate_duplicate_rows(damaged, damage_rate, rng)

    elif damage_type == "categorical_noise":
        _simulate_categorical_noise(damaged, damage_rate, rng)

    return damaged


def _simulate_missing_values(dataframe, rate, rng):
    """Replace randomly selected non-missing cells with missing values."""

    candidates = []

    for row_index in range(len(dataframe)):
        for column_index in range(len(dataframe.columns)):
            if pd.notna(dataframe.iat[row_index, column_index]):
                candidates.append((row_index, column_index))

    if not candidates:
        raise ValueError("No non-missing cells are available to damage.")

    count = max(1, int(len(candidates) * rate / 100))
    count = min(count, len(candidates))

    selected = rng.choice(len(candidates), size=count, replace=False)

    for selected_index in selected:
        row_index, column_index = candidates[int(selected_index)]
        dataframe.iat[row_index, column_index] = np.nan


def _simulate_numeric_noise(dataframe, rate, rng):
    """Add random Gaussian noise to selected numeric values."""

    numeric_columns = dataframe.select_dtypes(
        include=["number"]
    ).columns.tolist()

    if not numeric_columns:
        raise ValueError(
            "Numeric noise requires at least one numeric column."
        )

    # Use floating-point columns so decimal noise can be assigned safely.
    for column in numeric_columns:
        dataframe[column] = pd.to_numeric(
            dataframe[column], errors="coerce"
        ).astype(float)

    candidates = []

    for row_index in range(len(dataframe)):
        for column in numeric_columns:
            column_index = dataframe.columns.get_loc(column)
            value = dataframe.iat[row_index, column_index]

            if pd.notna(value) and np.isfinite(value):
                candidates.append((row_index, column_index))

    if not candidates:
        raise ValueError(
            "No valid numeric values are available to damage."
        )

    count = max(1, int(len(candidates) * rate / 100))
    count = min(count, len(candidates))

    selected = rng.choice(len(candidates), size=count, replace=False)

    for selected_index in selected:
        row_index, column_index = candidates[int(selected_index)]
        original_value = float(dataframe.iat[row_index, column_index])

        column_name = dataframe.columns[column_index]
        valid_values = dataframe[column_name].dropna()

        standard_deviation = float(valid_values.std())

        if not np.isfinite(standard_deviation) or standard_deviation == 0:
            standard_deviation = max(abs(original_value) * 0.05, 0.1)

        noise = rng.normal(
            loc=0.0,
            scale=standard_deviation * 0.1,
        )

        dataframe.iat[row_index, column_index] = original_value + noise


def _simulate_duplicate_rows(dataframe, rate, rng):
    """Append copies of randomly selected rows."""

    if len(dataframe) < 1:
        raise ValueError("At least one row is required.")

    count = max(1, int(len(dataframe) * rate / 100))
    count = min(count, len(dataframe))

    selected_indices = rng.choice(
        len(dataframe),
        size=count,
        replace=False,
    )

    duplicate_rows = dataframe.iloc[selected_indices].copy()

    return pd.concat(
        [dataframe, duplicate_rows],
        ignore_index=True,
    )


def _simulate_categorical_noise(dataframe, rate, rng):
    """Change selected categorical values to alternative values."""

    categorical_columns = dataframe.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    if not categorical_columns:
        raise ValueError(
            "Categorical noise requires at least one text or "
            "categorical column."
        )

    # Convert selected columns to object to permit new category values.
    for column in categorical_columns:
        dataframe[column] = dataframe[column].astype(object)

    candidates = []

    for row_index in range(len(dataframe)):
        for column in categorical_columns:
            column_index = dataframe.columns.get_loc(column)

            if pd.notna(dataframe.iat[row_index, column_index]):
                candidates.append((row_index, column_index))

    if not candidates:
        raise ValueError(
            "No valid categorical values are available to damage."
        )

    count = max(1, int(len(candidates) * rate / 100))
    count = min(count, len(candidates))

    selected = rng.choice(len(candidates), size=count, replace=False)

    for selected_index in selected:
        row_index, column_index = candidates[int(selected_index)]
        column_name = dataframe.columns[column_index]
        original_value = dataframe.iat[row_index, column_index]

        alternatives = [
            value
            for value in dataframe[column_name].dropna().unique()
            if value != original_value
        ]

        if alternatives:
            replacement = alternatives[
                int(rng.integers(0, len(alternatives)))
            ]
        else:
            replacement = "__SIMULATED_NOISE__"

        dataframe.iat[row_index, column_index] = replacement
