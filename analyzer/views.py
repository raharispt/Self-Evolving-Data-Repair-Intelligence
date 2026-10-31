
import os
import re
import uuid
from pathlib import Path

import pandas as pd
from django.conf import settings
from django.http import FileResponse, Http404
from django.shortcuts import render
from django.urls import reverse
from .ml_evaluator import evaluate_repair_strategies
from .damage_simulator import SUPPORTED_DAMAGE_TYPES, simulate_damage
from .repair_engine import REPAIR_STRATEGIES, repair_dataset
from .repair_comparison_engine import compare_repair_strategies


MAX_UPLOAD_SIZE = 20 * 1024 * 1024
ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}


def home(request):
    return render(request, "analyzer/home.html")


def _read_uploaded_dataset(uploaded_file):
    """Read and validate an uploaded CSV or Excel dataset."""

    filename = os.path.basename(uploaded_file.name)
    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError("Upload a CSV, XLSX, or XLS file.")

    if uploaded_file.size > MAX_UPLOAD_SIZE:
        raise ValueError("The maximum upload size is 20 MB.")

    if extension == ".csv":
        dataframe = pd.read_csv(uploaded_file)
    else:
        dataframe = pd.read_excel(uploaded_file)

    if dataframe.empty:
        raise ValueError("The uploaded dataset contains no data.")

    dataframe.columns = [str(column).strip() for column in dataframe.columns]

    if any(not column for column in dataframe.columns):
        raise ValueError("All dataset columns must have names.")

    if not dataframe.columns.is_unique:
        raise ValueError(
            "Duplicate column names were found. Rename them and upload again."
        )

    return dataframe


def _build_dataset_report(dataframe):
    """Create dataset statistics and a preview."""

    column_details = []

    for column in dataframe.columns:
        missing_count = int(dataframe[column].isna().sum())

        column_details.append({
            "name": str(column),
            "data_type": str(dataframe[column].dtype),
            "missing": missing_count,
            "missing_percent": round(
                missing_count / len(dataframe) * 100, 2
            ),
            "unique": int(dataframe[column].nunique(dropna=True)),
        })

    preview = dataframe.head(10).astype(object).where(
        pd.notna(dataframe.head(10)), ""
    )

    return {
        "row_count": len(dataframe),
        "column_count": len(dataframe.columns),
        "duplicate_count": int(dataframe.duplicated().sum()),
        "total_missing": int(dataframe.isna().sum().sum()),
        "columns": [str(column) for column in dataframe.columns],
        "column_details": column_details,
        "preview_rows": [
            [str(value)[:200] for value in row]
            for row in preview.values.tolist()
        ],
        "preview_count": len(preview),
    }


def _build_preview(dataframe):
    """Create a display-friendly table preview."""

    preview = dataframe.head(10).astype(object).where(
        pd.notna(dataframe.head(10)), ""
    )

    return (
        [str(column) for column in dataframe.columns],
        [
            [str(value)[:200] for value in row]
            for row in preview.values.tolist()
        ],
    )


def _media_directory():
    """Return the media directory, creating it if necessary."""

    media_root = getattr(settings, "MEDIA_ROOT", None)

    if media_root:
        directory = Path(media_root)
    else:
        directory = Path(settings.BASE_DIR) / "media"

    directory.mkdir(parents=True, exist_ok=True)
    return directory.resolve()


def upload_dataset(request):
    """Upload and inspect a dataset."""

    context = {"uploaded": False, "error": None}

    if request.method != "POST":
        return render(request, "analyzer/upload.html", context)

    uploaded_file = request.FILES.get("dataset")

    if uploaded_file is None:
        context["error"] = "Please select a dataset file."
        return render(request, "analyzer/upload.html", context)

    try:
        dataframe = _read_uploaded_dataset(uploaded_file)
        context.update(_build_dataset_report(dataframe))
        context["uploaded"] = True
        context["filename"] = os.path.basename(uploaded_file.name)

    except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        context["error"] = str(exc)

    except Exception as exc:
        import traceback
        traceback.print_exc()
        context["error"] = f"Comparison error: {type(exc).__name__}: {exc}"

    return render(request, "analyzer/upload.html", context)



def damage_simulation_page(request):
    """Simulate dataset damage and save the resulting CSV."""

    import traceback

    context = {
        "error": None,
        "damage_types": SUPPORTED_DAMAGE_TYPES,
        "damage_type": "missing",
        "damage_rate": 10,
        "damaged": False,
    }

    if request.method != "POST":
        return render(
            request,
            "analyzer/damage_simulation.html",
            context,
        )

    uploaded_file = request.FILES.get("dataset")
    damage_type = request.POST.get("damage_type", "missing")

    try:
        # Read and validate damage percentage.
        damage_rate = int(request.POST.get("damage_rate", "10"))

        if not 1 <= damage_rate <= 50:
            raise ValueError(
                "Damage rate must be between 1% and 50%."
            )

        # Validate selected damage type.
        if damage_type not in SUPPORTED_DAMAGE_TYPES:
            raise ValueError(
                "Please select a valid damage type."
            )

        # Validate uploaded file.
        if uploaded_file is None:
            raise ValueError(
                "Please select a dataset file."
            )

        # Read original dataset.
        original = _read_uploaded_dataset(uploaded_file)

        if original.empty:
            raise ValueError(
                "The uploaded dataset is empty."
            )

        # Generate damaged dataset.
        damaged_dataframe = simulate_damage(
            original.copy(deep=True),
            damage_type,
            damage_rate,
        )

        if damaged_dataframe is None:
            raise ValueError(
                "The damage simulation engine returned no dataset."
            )

        # Create output directory.
        output_directory = (
            _media_directory() / "damaged_datasets"
        )
        output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Save damaged dataset.
        filename = f"{uuid.uuid4().hex}.csv"
        output_path = output_directory / filename

        damaged_dataframe.to_csv(
            output_path,
            index=False,
        )

        # Generate dataset preview.
        columns, rows = _build_preview(damaged_dataframe)

        # Generate download URL.
        download_url = reverse(
            "analyzer:download_damaged_dataset",
            kwargs={"filename": filename},
        )

        # Update successful response.
        context.update({
            "damaged": True,
            "filename": os.path.basename(uploaded_file.name),
            "damage_type": damage_type,
            "damage_type_label": SUPPORTED_DAMAGE_TYPES[damage_type],
            "damage_rate": damage_rate,
            "original_rows": len(original),
            "damaged_rows": len(damaged_dataframe),
            "original_columns": len(original.columns),
            "damaged_missing": int(
                damaged_dataframe.isna().sum().sum()
            ),
            "download_url": download_url,
            "preview_columns": columns,
            "preview_rows": rows,
        })

    except (
        ValueError,
        pd.errors.ParserError,
        UnicodeDecodeError,
    ) as exc:

        context["error"] = str(exc)

    except Exception as exc:

        # Print the actual error in the VS Code terminal.
        traceback.print_exc()

        context["error"] = (
            f"Damage simulation error: "
            f"{type(exc).__name__}: {exc}"
        )

    return render(
        request,
        "analyzer/damage_simulation.html",
        context,
    )



def repair_page(request):
    """Apply a selected repair strategy to a dataset."""

    import traceback

    context = {
        "error": None,
        "strategies": REPAIR_STRATEGIES,
        "strategy": "combined",
        "repaired": False,
    }

    if request.method != "POST":
        return render(request, "analyzer/repair.html", context)

    uploaded_file = request.FILES.get("dataset")
    strategy = request.POST.get("strategy", "combined")

    try:
        # Validate the selected strategy.
        if strategy not in REPAIR_STRATEGIES:
            raise ValueError("Please select a valid repair strategy.")

        # Validate the uploaded file.
        if uploaded_file is None:
            raise ValueError("Please select a dataset file.")

        if uploaded_file.size == 0:
            raise ValueError("The uploaded file is empty.")

        # Read the original dataset.
        original = _read_uploaded_dataset(uploaded_file)

        if original.empty:
            raise ValueError("The dataset contains no rows to repair.")

        if len(original.columns) == 0:
            raise ValueError("The dataset contains no columns.")

        # Apply the selected repair strategy.
        repaired_dataframe, report = repair_dataset(
            original.copy(deep=True),
            strategy
        )

        if not isinstance(repaired_dataframe, pd.DataFrame):
            raise ValueError("The repair engine did not return a valid DataFrame.")

        # Save the repaired dataset.
        output_directory = _media_directory() / "repaired_datasets"
        output_directory.mkdir(parents=True, exist_ok=True)

        filename = f"{uuid.uuid4().hex}.csv"
        output_path = output_directory / filename

        repaired_dataframe.to_csv(output_path, index=False)

        # Generate a preview.
        columns, rows = _build_preview(repaired_dataframe)

        # Prepare the successful result.
        context.update({
            "repaired": True,
            "filename": os.path.basename(uploaded_file.name),
            "strategy": strategy,
            "strategy_label": REPAIR_STRATEGIES[strategy],
            "report": report,
            "download_url": reverse(
                "analyzer:download_repaired_dataset",
                kwargs={"filename": filename},
            ),
            "preview_columns": columns,
            "preview_rows": rows,
        })

    except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        context["error"] = str(exc)

    except Exception as exc:
        traceback.print_exc()
        context["error"] = (
            f"Repair error: {type(exc).__name__}: {exc}"
        )

    return render(request, "analyzer/repair.html", context)

def repair_comparison_page(request):
    """Compare repair strategies and prepare downloadable CSV files."""

    context = {
        "error": None,
        "compared": False,
        "download_url": None,
        "report_download_url": None,
    }

    if request.method != "POST":
        return render(
            request,
            "analyzer/repair_comparison.html",
            context,
        )

    uploaded_file = request.FILES.get("dataset")

    if uploaded_file is None:
        context["error"] = "Please select a dataset file."
        return render(
            request,
            "analyzer/repair_comparison.html",
            context,
        )

    try:
        # Read the uploaded CSV or Excel dataset.
        dataframe = _read_uploaded_dataset(uploaded_file)

        # Compare all available repair strategies.
        comparison = compare_repair_strategies(dataframe)

        download_url = None
        report_download_url = None

        # Prepare the best repaired dataset for download.
        best_strategy = comparison.get("best_strategy")

        if best_strategy:
            strategy_key = best_strategy["strategy"]

            repaired_dataframe, _ = repair_dataset(
                dataframe.copy(deep=True),
                strategy_key,
            )

            output_directory = (
                _media_directory() / "repaired_comparison_datasets"
            )
            output_directory.mkdir(parents=True, exist_ok=True)

            filename = f"{uuid.uuid4().hex}.csv"
            output_path = output_directory / filename
            repaired_dataframe.to_csv(output_path, index=False)

            download_url = reverse(
                "analyzer:download_repair_comparison_dataset",
                kwargs={"filename": filename},
            )

        # Prepare a CSV report containing every strategy's results.
        if comparison["results"]:
            report_rows = []

            for result in comparison["results"]:
                report_rows.append({
                    "Strategy": result["strategy_label"],
                    "Strategy Key": result["strategy"],
                    "Status": (
                        "Success" if result["success"] else "Failed"
                    ),
                    "Original Rows": result["original_rows"],
                    "Repaired Rows": result["repaired_rows"],
                    "Original Missing Values": result["original_missing"],
                    "Repaired Missing Values": result["repaired_missing"],
                    "Missing Values Reduced": result["missing_reduction"],
                    "Original Duplicate Rows": result["original_duplicates"],
                    "Repaired Duplicate Rows": result["repaired_duplicates"],
                    "Duplicate Rows Reduced": result["duplicate_reduction"],
                    "Error": result["error"],
                })

            report_dataframe = pd.DataFrame(report_rows)

            report_directory = (
                _media_directory() / "repair_comparison_reports"
            )
            report_directory.mkdir(parents=True, exist_ok=True)

            report_filename = f"{uuid.uuid4().hex}.csv"
            report_path = report_directory / report_filename

            report_dataframe.to_csv(report_path, index=False)

            report_download_url = reverse("analyzer:download_repair_comparison_report",
                kwargs={"filename": report_filename},
            )

        # Build the template context only after generating both URLs.
        context.update({
            "compared": True,
            "filename": os.path.basename(uploaded_file.name),
            "original_metrics": comparison["original_metrics"],
            "results": comparison["results"],
            "successful_count": comparison["successful_count"],
            "failed_count": comparison["failed_count"],
            "best_strategy": comparison["best_strategy"],
            "download_url": download_url,
            "report_download_url": report_download_url,
        })

        if comparison["successful_count"] == 0:
            context["error"] = (
                "None of the repair strategies completed successfully. "
                "Try another dataset or inspect the repair engine."
            )

    except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        context["error"] = str(exc)

    except Exception as exc:
        import traceback
        traceback.print_exc()
        context["error"] = (
            f"Comparison error: {type(exc).__name__}: {exc}"
        )

    return render(
        request,
        "analyzer/repair_comparison.html",
        context,
    )
def _download_generated_csv(filename, subdirectory, download_name):
    """Safely locate and return a generated CSV file."""

    if not re.fullmatch(r"[0-9a-f]{32}\.csv", filename):
        raise Http404("Dataset file not found.")

    output_directory = (_media_directory() / subdirectory).resolve()
    output_path = (output_directory / filename).resolve()

    if output_path.parent != output_directory or not output_path.is_file():
        raise Http404("Dataset file not found.")

    return FileResponse(
        open(output_path, "rb"),
        as_attachment=True,
        filename=download_name,
        content_type="text/csv",
    )


def download_damaged_dataset(request, filename):
    return _download_generated_csv(
        filename,
        "damaged_datasets",
        "damaged_dataset.csv",
    )


def download_repaired_dataset(request, filename):
    return _download_generated_csv(
        filename,
        "repaired_datasets",
        "repaired_dataset.csv",
    )
def download_repair_comparison_dataset(request, filename):
    return _download_generated_csv(
        filename,
        "repaired_comparison_datasets",
        "best_repaired_dataset.csv",
    )
def download_repair_comparison_report(request, filename):
    return _download_generated_csv(
        filename,
        "repair_comparison_reports",
        "repair_strategy_comparison_report.csv",
    )

def ml_evaluation_page(request):
    """Evaluate ML performance before and after dataset repair."""

    context = {
        "error": None,
        "evaluated": False,
        "columns": [],
        "results": [],
        "target_column": "",
        "evaluation": None,
    }

    if request.method != "POST":
        return render(
            request,
            "analyzer/ml_evaluation.html",
            context,
        )

    uploaded_file = request.FILES.get("dataset")
    target_column = request.POST.get("target_column", "").strip()

    if uploaded_file is None:
        context["error"] = "Please select a CSV or Excel dataset."
        return render(
            request,
            "analyzer/ml_evaluation.html",
            context,
        )

    try:
        dataframe = _read_uploaded_dataset(uploaded_file)

        context["columns"] = dataframe.columns.tolist()
        context["target_column"] = target_column

        if not target_column:
            context["error"] = "Please select a target column."
            return render(
                request,
                "analyzer/ml_evaluation.html",
                context,
            )

        if target_column not in dataframe.columns:
            context["error"] = "The selected target column is invalid."
            return render(
                request,
                "analyzer/ml_evaluation.html",
                context,
            )

        evaluation = evaluate_repair_strategies(
            dataframe,
            target_column,
        )

        context.update({
            "evaluated": True,
            "filename": uploaded_file.name,
            "evaluation": evaluation,
            "results": evaluation["results"],
            "target_column": target_column,
        })

    except Exception as exc:
        context["error"] = str(exc)

    return render(
        request,
        "analyzer/ml_evaluation.html",
        context,
    )

