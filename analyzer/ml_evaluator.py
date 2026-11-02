
import numpy as np
import pandas as pd
import gc

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .repair_engine import REPAIR_STRATEGIES


RANDOM_STATE = 42
TEST_SIZE = 0.20


def _detect_task(target):
    """Determine whether the target is classification or regression."""

    if (
        pd.api.types.is_object_dtype(target)
        or pd.api.types.is_string_dtype(target)
        or pd.api.types.is_bool_dtype(target)
        or isinstance(target.dtype, pd.CategoricalDtype)
    ):
        return "classification"

    if target.nunique(dropna=True) <= 20:
        return "classification"

    return "regression"


def _build_model_pipeline(X):
    """
    Build model preprocessing using training data only.

    Missing numeric values use a constant placeholder and a missing-value
    indicator. Missing categorical values receive a separate category.

    This provides a consistent baseline without silently applying the
    same median/mode repair used by the explicit repair strategies.
    """

    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = [
        column
        for column in X.columns
        if column not in numeric_columns
    ]

    transformers = []

    if numeric_columns:
        numeric_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value=0,
                    add_indicator=True,
                    keep_empty_features=True,
                ),
            ),
        ])

        transformers.append((
            "numeric",
            numeric_pipeline,
            numeric_columns,
        ))

    if categorical_columns:
        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="__MISSING__",
                    keep_empty_features=True,
                ),
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ])

        transformers.append((
            "categorical",
            categorical_pipeline,
            categorical_columns,
        ))

    if not transformers:
        raise ValueError(
            "The dataset has no usable feature columns."
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


def _score_model(y_true, predictions, task):
    """Calculate the appropriate evaluation metrics."""

    if task == "classification":
        return {
            "accuracy": round(
                float(accuracy_score(y_true, predictions)), 4
            ),
            "f1_score": round(
                float(
                    f1_score(
                        y_true,
                        predictions,
                        average="weighted",
                        zero_division=0,
                    )
                ),
                4,
            ),
            "r2_score": None,
            "mae": None,
        }

    return {
        "accuracy": None,
        "f1_score": None,
        "r2_score": round(
            float(r2_score(y_true, predictions)), 4
        ),
        "mae": round(
            float(mean_absolute_error(y_true, predictions)), 4
        ),
    }



def _fit_model(
    X_train,
    y_train,
    task,
    resource_efficient=False,
):
    """Fit preprocessing and a Random Forest model."""

    preprocessing = _build_model_pipeline(X_train)

    if resource_efficient:
        n_estimators = 12
        max_depth = 8
        min_samples_leaf = 3
        max_features = "sqrt"
        n_jobs = 1
    else:
        n_estimators = 150
        max_depth = None
        min_samples_leaf = 1
        max_features = "sqrt"
        n_jobs = 1

    if task == "classification":
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            n_jobs=n_jobs,
        )
    else:
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            random_state=RANDOM_STATE,
            n_jobs=n_jobs,
        )

    pipeline = Pipeline([
        ("preprocessing", preprocessing),
        ("model", model),
    ])

    pipeline.fit(X_train, y_train)

    return pipeline

def _learn_repair_parameters(X_train, strategy):
    """Learn repair values and outlier limits from training data only."""

    parameters = {
        "strategy": strategy,
        "fill_values": {},
        "outlier_bounds": {},
    }

    numeric_columns = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    if strategy in {"mean", "median", "mode", "combined"}:
        for column in X_train.columns:
            series = X_train[column]

            if strategy == "mean" and column in numeric_columns:
                value = series.mean()

            elif (
                strategy in {"median", "combined"}
                and column in numeric_columns
            ):
                value = series.median()

            else:
                modes = series.mode(dropna=True)
                value = modes.iloc[0] if not modes.empty else np.nan

            parameters["fill_values"][column] = value

    if strategy in {"outlier", "combined"}:
        for column in numeric_columns:
            values = X_train[column].dropna()

            if values.empty:
                continue

            q1 = values.quantile(0.25)
            q3 = values.quantile(0.75)
            iqr = q3 - q1

            if not np.isfinite(iqr):
                continue

            parameters["outlier_bounds"][column] = (
                q1 - 1.5 * iqr,
                q3 + 1.5 * iqr,
            )

    return parameters


def _apply_repair(X, parameters, remove_duplicates=False):
    """Apply repair parameters learned from the training split."""

    repaired = X.copy(deep=True)

    for column, value in parameters["fill_values"].items():
        if column in repaired.columns and pd.notna(value):
            repaired[column] = repaired[column].fillna(value)

    for column, bounds in parameters["outlier_bounds"].items():
        if column in repaired.columns:
            lower, upper = bounds

            repaired[column] = repaired[column].clip(
                lower=lower,
                upper=upper,
            )

    # Duplicate removal is handled separately with target labels.
    # This avoids removing rows that have different target values.
    if remove_duplicates:
        repaired = repaired.copy()

    return repaired


def _prepare_feature_splits(X_train, X_test, strategy):
    """
    Prepare training and testing features.

    Repair parameters are learned from training data only and then applied
    to both splits. Duplicate removal is deliberately handled separately.
    """

    if strategy == "original":
        return X_train.copy(), X_test.copy()

    parameters = _learn_repair_parameters(
        X_train,
        strategy,
    )

    X_train_repaired = _apply_repair(
        X_train,
        parameters,
    )

    X_test_repaired = _apply_repair(
        X_test,
        parameters,
    )

    return X_train_repaired, X_test_repaired


def _remove_duplicate_training_rows(X_train, y_train):
    """
    Remove duplicate training observations while preserving target labels.

    Rows are considered duplicates only when both their features and
    their target labels match. Identical features with different labels
    are retained.
    """

    combined = X_train.copy(deep=True)
    combined["__evaluation_target__"] = y_train

    keep_mask = ~combined.duplicated(keep="first")

    return (
        X_train.loc[keep_mask].copy(),
        y_train.loc[keep_mask].copy(),
    )


def _remove_unusable_columns(X_train, X_test):
    """Remove columns that have no usable training values."""

    usable_columns = [
        column
        for column in X_train.columns
        if not X_train[column].isna().all()
    ]

    if not usable_columns:
        raise ValueError(
            "No usable feature columns remain after repair."
        )

    return (
        X_train[usable_columns].copy(),
        X_test.reindex(columns=usable_columns).copy(),
    )


def _get_identifier_columns(X):
    """Identify common ID columns that should not be model features."""

    identifier_names = {
        "id",
        "customer_id",
        "customerid",
        "client_id",
        "clientid",
        "user_id",
        "userid",
        "record_id",
        "recordid",
    }

    return [
        column
        for column in X.columns
        if (
            str(column).strip().lower() in identifier_names
            or str(column).strip().lower().endswith("_id")
        )
    ]


def evaluate_repair_strategies(dataframe, target_column):
    """
    Compare the baseline dataset with repaired feature datasets.

    The target is never repaired. All strategies use the same train/test
    split. Repair parameters are learned only from training features.

    Duplicate removal checks both features and target labels.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if dataframe.empty:
        raise ValueError("The dataset is empty.")

    if target_column not in dataframe.columns:
        raise ValueError("Select a valid target column.")

    working = dataframe.copy(deep=True)
    working = working.dropna(subset=[target_column])

    if len(working) < 10:
        raise ValueError(
            "At least 10 rows with a known target value are required."
        )

    small_dataset_warning = None

    if len(working) < 100:
        small_dataset_warning = (
            f"This dataset contains only {len(working)} usable rows. "
            "Evaluation scores may be unstable. Use at least 100 rows "
            "for an initial experiment, and preferably several hundred "
            "or more for stronger evidence."
        )

    y = working[target_column]

    X = working.drop(columns=[target_column]).copy()

    identifier_columns = _get_identifier_columns(X)

    if identifier_columns:
        X = X.drop(columns=identifier_columns)

    if X.shape[1] == 0:
        raise ValueError(
            "The dataset must contain at least one feature column "
            "besides the target."
        )

    if y.nunique(dropna=True) < 2:
        raise ValueError(
            "The target column must contain at least two distinct values."
        )

    task = _detect_task(y)

    if task == "classification":
        class_counts = y.value_counts()

        if class_counts.min() < 2:
            raise ValueError(
                "Each target class needs at least two rows for "
                "classification evaluation."
            )

        stratify_values = y

    else:
        stratify_values = None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratify_values,
    )

    strategies = [("original", "Original Dataset")]
    strategies.extend(REPAIR_STRATEGIES.items())

    results = []

    for strategy_key, strategy_label in strategies:
        try:
            X_train_repaired, X_test_repaired = (
                _prepare_feature_splits(
                    X_train,
                    X_test,
                    strategy_key,
                )
            )

            y_train_repaired = y_train.loc[
                X_train_repaired.index
            ].copy()

            y_test_repaired = y_test.loc[
                X_test_repaired.index
            ].copy()

            if strategy_key in {"duplicates", "combined"}:
                X_train_repaired, y_train_repaired = (
                    _remove_duplicate_training_rows(
                        X_train_repaired,
                        y_train_repaired,
                    )
                )

            if len(X_train_repaired) < 2:
                raise ValueError(
                    "Fewer than two training rows remain after repair."
                )

            if len(X_test_repaired) < 1:
                raise ValueError("No test rows remain.")

            if (
                task == "classification"
                and y_train_repaired.nunique() < 2
            ):
                raise ValueError(
                    "Fewer than two target classes remain in training."
                )

            X_train_repaired, X_test_repaired = (
                _remove_unusable_columns(
                    X_train_repaired,
                    X_test_repaired,
                )
            )

            model = _fit_model(
                X_train_repaired,
                y_train_repaired,
                task,
            )

            predictions = model.predict(X_test_repaired)

            metrics = _score_model(
                y_test_repaired,
                predictions,
                task,
            )

            results.append({
                "strategy": strategy_key,
                "strategy_label": strategy_label,
                "success": True,
                "train_rows": len(X_train_repaired),
                "test_rows": len(X_test_repaired),
                **metrics,
                "error": "",
            })

        except Exception as exc:
            results.append({
                "strategy": strategy_key,
                "strategy_label": strategy_label,
                "success": False,
                "train_rows": None,
                "test_rows": None,
                "accuracy": None,
                "f1_score": None,
                "r2_score": None,
                "mae": None,
                "error": str(exc),
            })

    successful = [
        result
        for result in results
        if result["success"]
    ]

    if task == "classification":
        best_result = (
            max(successful, key=lambda item: item["f1_score"])
            if successful else None
        )

        primary_metric = "Weighted F1-score"

    else:
        valid_r2 = [
            result for result in successful
            if (
                result["r2_score"] is not None
                and np.isfinite(result["r2_score"])
            )
        ]

        if valid_r2:
            best_result = max(
                valid_r2,
                key=lambda item: item["r2_score"],
            )

            primary_metric = "R² score"

        else:
            valid_mae = [
                result for result in successful
                if (
                    result["mae"] is not None
                    and np.isfinite(result["mae"])
                )
            ]

            best_result = (
                min(valid_mae, key=lambda item: item["mae"])
                if valid_mae else None
            )

            primary_metric = (
                "Mean Absolute Error (lower is better)"
            )

    return {
        "target_column": target_column,
        "task": task,
        "primary_metric": primary_metric,
        "results": results,
        "successful_count": len(successful),
        "failed_count": len(results) - len(successful),
        "best_result": best_result,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "warning": small_dataset_warning,
    }
