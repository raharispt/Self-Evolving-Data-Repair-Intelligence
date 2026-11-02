
import gc

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import train_test_split

from .ml_evaluator import (
    _detect_task,
    _prepare_feature_splits,
    _remove_unusable_columns,
    _remove_duplicate_training_rows,
    _fit_model,
)
from .repair_engine import REPAIR_STRATEGIES


DEFAULT_REPEATS = 5
TEST_SIZE = 0.20
BASE_RANDOM_STATE = 42
IMPROVEMENT_TOLERANCE = 0.0001


def evaluate_repair_strategies_repeated(
    dataframe,
    target_column,
    repeats=DEFAULT_REPEATS,
):
    """Evaluate repair strategies across randomized train/test splits."""

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if dataframe.empty:
        raise ValueError("The dataset is empty.")

    if target_column not in dataframe.columns:
        raise ValueError("Select a valid target column.")

    if not isinstance(repeats, int) or isinstance(repeats, bool):
        raise ValueError("Repetitions must be an integer between 2 and 30.")

    if not 2 <= repeats <= 30:
        raise ValueError("Repetitions must be between 2 and 30.")

    working = dataframe.dropna(subset=[target_column]).copy()

    if len(working) < 10:
        raise ValueError(
            "At least 10 rows with a known target are required."
        )

    small_dataset_warning = None

    if len(working) < 100:
        small_dataset_warning = (
            f"Only {len(working)} rows have a known target value. "
            "Scores may be unstable."
        )

    y = working[target_column]
    X = working.drop(columns=[target_column]).copy()

    identifier_names = {
        "id", "customer_id", "customerid",
        "client_id", "clientid", "user_id",
        "userid", "record_id", "recordid",
    }

    identifier_columns = [
        column for column in X.columns
        if (
            str(column).strip().lower() in identifier_names
            or str(column).strip().lower().endswith("_id")
        )
    ]

    if identifier_columns:
        X = X.drop(columns=identifier_columns)

    if X.empty:
        raise ValueError(
            "The dataset must contain at least one feature besides the target."
        )

    if y.nunique(dropna=True) < 2:
        raise ValueError(
            "The target must contain at least two distinct values."
        )

    task = _detect_task(y)

    if task == "classification":
        if y.value_counts().min() < 2:
            raise ValueError(
                "Each target class needs at least two examples."
            )

        stratify_values = y
        primary_metric = "Weighted F1-score"
    else:
        stratify_values = None
        primary_metric = "R² score"

    strategies = [("original", "Original Dataset")]
    strategies.extend(REPAIR_STRATEGIES.items())

    all_runs = []

    grouped_scores = {
        key: {
            "strategy_label": label,
            "accuracy": [],
            "f1_score": [],
            "r2_score": [],
            "mae": [],
            "successful_runs": 0,
            "failed_runs": 0,
            "errors": [],
        }
        for key, label in strategies
    }

    for repeat_number in range(repeats):
        split_seed = BASE_RANDOM_STATE + repeat_number

        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=TEST_SIZE,
                random_state=split_seed,
                stratify=stratify_values,
            )
        except ValueError as exc:
            raise ValueError(
                f"Unable to create train/test split: {exc}"
            ) from exc

        for strategy_key, strategy_label in strategies:

            record = {
                "repeat": repeat_number + 1,
                "strategy": strategy_key,
                "strategy_label": strategy_label,
                "success": False,
                "train_rows": None,
                "test_rows": None,
                "accuracy": None,
                "f1_score": None,
                "r2_score": None,
                "mae": None,
                "error": "",
            }

            model = None
            predictions = None
            X_train_repaired = None
            X_test_repaired = None
            y_train_repaired = None
            y_test_repaired = None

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

                # Remove duplicate training rows only.
                # Never remove rows from the held-out test set.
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
                    resource_efficient=True,
                )

                predictions = model.predict(X_test_repaired)

                if task == "classification":
                    accuracy = float(
                        accuracy_score(y_test_repaired, predictions)
                    )

                    weighted_f1 = float(
                        f1_score(
                            y_test_repaired,
                            predictions,
                            average="weighted",
                            zero_division=0,
                        )
                    )

                    record.update({
                        "accuracy": round(accuracy, 4),
                        "f1_score": round(weighted_f1, 4),
                    })

                    grouped_scores[strategy_key]["accuracy"].append(
                        accuracy
                    )
                    grouped_scores[strategy_key]["f1_score"].append(
                        weighted_f1
                    )

                else:
                    r2 = (
                        float(r2_score(y_test_repaired, predictions))
                        if len(y_test_repaired) >= 2
                        else np.nan
                    )

                    mae = float(
                        mean_absolute_error(
                            y_test_repaired,
                            predictions,
                        )
                    )

                    record.update({
                        "r2_score": (
                            round(r2, 4)
                            if np.isfinite(r2)
                            else None
                        ),
                        "mae": round(mae, 4),
                    })

                    if np.isfinite(r2):
                        grouped_scores[strategy_key]["r2_score"].append(
                            r2
                        )

                    grouped_scores[strategy_key]["mae"].append(mae)

                record["success"] = True
                record["train_rows"] = len(X_train_repaired)
                record["test_rows"] = len(X_test_repaired)

                grouped_scores[strategy_key]["successful_runs"] += 1

            except Exception as exc:
                record["error"] = str(exc)
                grouped_scores[strategy_key]["failed_runs"] += 1
                grouped_scores[strategy_key]["errors"].append(str(exc))

            finally:
                del model
                del predictions
                del X_train_repaired
                del X_test_repaired
                del y_train_repaired
                del y_test_repaired
                gc.collect()

            all_runs.append(record)

        del X_train, X_test, y_train, y_test
        gc.collect()

    summary = []

    for strategy_key, strategy_label in strategies:
        values = grouped_scores[strategy_key]

        result = {
            "strategy": strategy_key,
            "strategy_label": strategy_label,
            "successful_runs": values["successful_runs"],
            "failed_runs": values["failed_runs"],
            "accuracy_mean": None,
            "accuracy_std": None,
            "f1_mean": None,
            "f1_std": None,
            "r2_mean": None,
            "r2_std": None,
            "mae_mean": None,
            "mae_std": None,
            "errors": values["errors"][:3],
            "comparison_metric": None,
            "baseline_value": None,
            "improvement_value": None,
            "improvement_points": None,
            "improvement_status": "Not comparable",
            "warning": small_dataset_warning,
        }

        for metric in ("accuracy", "f1_score", "r2_score", "mae"):
            scores = np.asarray(values[metric], dtype=float)
            scores = scores[np.isfinite(scores)]

            if len(scores):
                mean_value = float(np.mean(scores))
                std_value = float(np.std(scores, ddof=0))

                if metric == "f1_score":
                    result["f1_mean"] = round(mean_value, 4)
                    result["f1_std"] = round(std_value, 4)
                elif metric == "r2_score":
                    result["r2_mean"] = round(mean_value, 4)
                    result["r2_std"] = round(std_value, 4)
                else:
                    result[f"{metric}_mean"] = round(mean_value, 4)
                    result[f"{metric}_std"] = round(std_value, 4)

        summary.append(result)

    baseline = next(
        (item for item in summary if item["strategy"] == "original"),
        None,
    )

    if task == "classification":
        comparison_metric = "Weighted F1-score"
        metric_key = "f1_mean"
        higher_is_better = True
    elif baseline and baseline["r2_mean"] is not None:
        comparison_metric = "R² score"
        metric_key = "r2_mean"
        higher_is_better = True
    else:
        comparison_metric = "Mean Absolute Error"
        metric_key = "mae_mean"
        higher_is_better = False
        primary_metric = "Mean Absolute Error (lower is better)"

    baseline_value = (
        baseline.get(metric_key) if baseline is not None else None
    )

    for item in summary:
        item["comparison_metric"] = comparison_metric
        item["baseline_value"] = baseline_value

        strategy_value = item.get(metric_key)

        if item["strategy"] == "original":
            if baseline_value is not None:
                item["improvement_value"] = 0.0
                item["improvement_points"] = 0.0
                item["improvement_status"] = "Baseline"
            else:
                item["improvement_status"] = "Baseline unavailable"
            continue

        if (
            baseline_value is None
            or strategy_value is None
            or item["successful_runs"] == 0
        ):
            item["improvement_status"] = "Not comparable"
            continue

        difference = (
            strategy_value - baseline_value
            if higher_is_better
            else baseline_value - strategy_value
        )

        difference = round(float(difference), 4)

        item["improvement_value"] = difference
        item["improvement_points"] = round(difference * 100, 2)

        if difference > IMPROVEMENT_TOLERANCE:
            item["improvement_status"] = "Improved"
        elif difference < -IMPROVEMENT_TOLERANCE:
            item["improvement_status"] = "Declined"
        else:
            item["improvement_status"] = "Unchanged"

    successful_summaries = [
        item for item in summary
        if item["successful_runs"] > 0
    ]

    if task == "classification":
        eligible = [
            item for item in successful_summaries
            if item["f1_mean"] is not None
        ]

        best_result = (
            max(eligible, key=lambda item: item["f1_mean"])
            if eligible else None
        )
    else:
        eligible = [
            item for item in successful_summaries
            if item["r2_mean"] is not None
        ]

        if eligible:
            best_result = max(
                eligible,
                key=lambda item: item["r2_mean"],
            )
        else:
            eligible = [
                item for item in successful_summaries
                if item["mae_mean"] is not None
            ]

            best_result = (
                min(eligible, key=lambda item: item["mae_mean"])
                if eligible else None
            )

    improved_strategies = [
        item for item in summary
        if (
            item["strategy"] != "original"
            and item["improvement_status"] == "Improved"
        )
    ]

    best_improvement_result = (
        max(
            improved_strategies,
            key=lambda item: item["improvement_value"],
        )
        if improved_strategies else None
    )

    if baseline_value is None:
        improvement_message = (
            "Improvement could not be calculated because the original "
            "dataset did not produce a usable baseline metric."
        )
    elif best_improvement_result is not None:
        improvement_message = (
            f"{best_improvement_result['strategy_label']} performed "
            f"better than the original dataset on {comparison_metric}."
        )
    else:
        improvement_message = (
            "No repair strategy showed a measurable improvement over "
            "the original dataset on the selected comparison metric."
        )

    return {
        "target_column": target_column,
        "task": task,
        "primary_metric": primary_metric,
        "comparison_metric": comparison_metric,
        "baseline_value": baseline_value,
        "improvement_message": improvement_message,
        "repeats": repeats,
        "summary": summary,
        "runs": all_runs,
        "successful_count": sum(
            1 for item in all_runs if item["success"]
        ),
        "failed_count": sum(
            1 for item in all_runs if not item["success"]
        ),
        "best_result": best_result,
        "best_improvement_result": best_improvement_result,
        "excluded_identifier_columns": identifier_columns,
    }
