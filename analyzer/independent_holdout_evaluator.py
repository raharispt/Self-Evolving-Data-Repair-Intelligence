
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


RANDOM_STATE = 42
TEST_SIZE = 0.20

STRATEGIES = [
    "Original Dataset",
    "Mean Imputation",
    "Median Imputation",
    "Mode Imputation",
    "Outlier Treatment (IQR)",
    "Duplicate Removal",
    "Combined Repair",
]


def _is_identifier_column(column_name, series):
    name = str(column_name).lower().strip()

    if name in {
        "id",
        "customer_id",
        "user_id",
        "record_id",
        "row_id",
        "index",
    }:
        return True

    if name.endswith("_id"):
        return True

    if series.nunique(dropna=True) == len(series):
        if "id" in name or name == "index":
            return True

    return False


def _learn_repair_parameters(train_data):
    parameters = {
        "mean": {},
        "median": {},
        "mode": {},
        "lower": {},
        "upper": {},
    }

    for column in train_data.columns:
        series = train_data[column]

        if pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors="coerce").dropna()

            if not values.empty:
                parameters["mean"][column] = float(values.mean())
                parameters["median"][column] = float(values.median())

                q1 = values.quantile(0.25)
                q3 = values.quantile(0.75)
                iqr = q3 - q1

                parameters["lower"][column] = float(q1 - 1.5 * iqr)
                parameters["upper"][column] = float(q3 + 1.5 * iqr)

        non_missing = series.dropna()

        if not non_missing.empty:
            modes = non_missing.mode()

            if not modes.empty:
                parameters["mode"][column] = modes.iloc[0]

    return parameters


def _repair_features(data, strategy, parameters):
    repaired = data.copy(deep=True)

    if strategy in {
        "Mean Imputation",
        "Combined Repair",
    }:
        for column, value in parameters["mean"].items():
            repaired[column] = repaired[column].fillna(value)

    elif strategy == "Median Imputation":
        for column, value in parameters["median"].items():
            repaired[column] = repaired[column].fillna(value)

    elif strategy == "Mode Imputation":
        for column, value in parameters["mode"].items():
            repaired[column] = repaired[column].fillna(value)

    if strategy in {
        "Outlier Treatment (IQR)",
        "Combined Repair",
    }:
        for column in parameters["lower"]:
            lower = parameters["lower"][column]
            upper = parameters["upper"][column]

            repaired[column] = pd.to_numeric(
                repaired[column],
                errors="coerce",
            ).clip(lower=lower, upper=upper)

    return repaired


def _build_model():
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent",
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                ),
            ),
        ]
    )

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                lambda x: x.select_dtypes(
                    include=["number"]
                ).columns.tolist(),
            ),
            (
                "categorical",
                categorical_pipeline,
                lambda x: x.select_dtypes(
                    exclude=["number"]
                ).columns.tolist(),
            ),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=RANDOM_STATE,
                    class_weight="balanced",
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _evaluate_model(X_train, X_test, y_train, y_test):
    model = _build_model()

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    return {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "precision": float(
            precision_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0,
            )
        ),
        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
        ).tolist(),
        "classification_report": classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0,
        ),
    }


def evaluate_independent_holdout(
    dataframe,
    target_column,
):
    if not isinstance(dataframe, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame.")

    if dataframe.empty:
        raise ValueError("The dataset is empty.")

    if target_column not in dataframe.columns:
        raise ValueError("Target column not found.")

    data = dataframe.copy(deep=True)
    data = data.dropna(subset=[target_column])

    if len(data) < 50:
        raise ValueError(
            "At least 50 rows are required for holdout evaluation."
        )

    y = data[target_column]
    X = data.drop(columns=[target_column])

    identifier_columns = [
        column
        for column in X.columns
        if _is_identifier_column(column, X[column])
    ]

    X = X.drop(columns=identifier_columns)

    if X.empty:
        raise ValueError("No usable feature columns were found.")

    if y.nunique() < 2:
        raise ValueError(
            "The target column must contain at least two classes."
        )

    class_counts = y.value_counts()

    if class_counts.min() < 2:
        raise ValueError(
            "Every target class must contain at least two records."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Learn repair values and outlier boundaries from training data only.
    repair_parameters = _learn_repair_parameters(X_train)

    results = []

    for strategy in STRATEGIES:
        try:
            if strategy == "Original Dataset":
                repaired_train = X_train.copy(deep=True)
                repaired_test = X_test.copy(deep=True)

            elif strategy == "Duplicate Removal":
                repaired_train = X_train.loc[
                    ~X_train.duplicated()
                ].copy()

                repaired_test = X_test.copy(deep=True)

                train_target = y_train.loc[
                    repaired_train.index
                ]

            else:
                repaired_train = _repair_features(
                    X_train,
                    strategy,
                    repair_parameters,
                )

                repaired_test = _repair_features(
                    X_test,
                    strategy,
                    repair_parameters,
                )

            if strategy != "Duplicate Removal":
                train_target = y_train.copy()

            metrics = _evaluate_model(
                repaired_train,
                repaired_test,
                train_target,
                y_test,
            )

            results.append({
                "strategy": strategy,
                "status": "Success",
                **metrics,
                "training_rows": len(repaired_train),
                "test_rows": len(repaired_test),
                "error": None,
            })

        except Exception as exc:
            results.append({
                "strategy": strategy,
                "status": "Failed",
                "error": str(exc),
            })

    successful_results = [
        result
        for result in results
        if result["status"] == "Success"
    ]

    if not successful_results:
        raise RuntimeError(
            "All holdout evaluation strategies failed."
        )

    best_result = max(
        successful_results,
        key=lambda result: result["weighted_f1"],
    )

    original_result = next(
        (
            result
            for result in successful_results
            if result["strategy"] == "Original Dataset"
        ),
        None,
    )

    improvement = None

    if original_result:
        improvement = (
            best_result["weighted_f1"]
            - original_result["weighted_f1"]
        )

    return {
        "target_column": target_column,
        "task": "Classification",
        "total_rows": len(data),
        "training_rows": len(X_train),
        "test_rows": len(X_test),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "excluded_identifier_columns": identifier_columns,
        "results": results,
        "successful_runs": len(successful_results),
        "failed_runs": len(results) - len(successful_results),
        "best_strategy": best_result["strategy"],
        "best_weighted_f1": best_result["weighted_f1"],
        "original_weighted_f1": (
            original_result["weighted_f1"]
            if original_result
            else None
        ),
        "improvement": improvement,
    }
