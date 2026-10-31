
from pathlib import Path
from uuid import uuid4
from io import BytesIO
import json
import math

import pandas as pd

from django.conf import settings
from django.http import HttpResponse
from django.shortcuts import render
from django.views.decorators.http import require_http_methods

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
)

from .views import _read_uploaded_dataset
from .ml_evaluator import evaluate_repair_strategies
from .repeated_evaluator import evaluate_repair_strategies_repeated
from .independent_holdout_evaluator import evaluate_independent_holdout

# NEW: Import the ML evaluation history model.
from .models import MLEvaluationHistory


ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}


def _evaluation_directory():
    """Return a directory for temporarily saved evaluation datasets."""
    directory = (
        Path(settings.MEDIA_ROOT)
        if settings.MEDIA_ROOT
        else Path(settings.BASE_DIR) / "media"
    )

    directory = directory / "ml_evaluation_uploads"
    directory.mkdir(parents=True, exist_ok=True)

    return directory


def _read_saved_dataset(token):
    """Read a previously uploaded dataset using its session token."""
    if not token or not token.replace("-", "").isalnum():
        return None

    path = _evaluation_directory() / f"{token}.csv"

    if not path.exists():
        return None

    try:
        return pd.read_csv(path)
    except Exception:
        return None


def _save_uploaded_dataset(uploaded_file):
    """Validate and save an uploaded dataset as a temporary CSV."""
    extension = Path(uploaded_file.name).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError("Upload a CSV, XLSX, or XLS file.")

    dataframe = _read_uploaded_dataset(uploaded_file)

    if dataframe.empty:
        raise ValueError("The uploaded dataset is empty.")

    token = uuid4().hex
    destination = _evaluation_directory() / f"{token}.csv"

    dataframe.to_csv(destination, index=False)

    return token, dataframe


def _json_safe(value):
    """Convert evaluation output into values supported by JSON sessions."""
    if isinstance(value, dict):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]

    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except (ValueError, TypeError):
            pass

    if value is None or isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    return str(value)


# NEW: Save a completed independent evaluation in the database.
def _save_ml_evaluation_history(results, filename):
    """
    Save independent holdout evaluation results to the database.
    """

    if not results:
        return None

    successful_runs = results.get("successful_runs", 0)

    if not successful_runs:
        return None

    history = MLEvaluationHistory.objects.create(
        dataset_name=filename or "uploaded_dataset.csv",
        target_column=str(results.get("target_column", "")),
        task=str(results.get("task", "")),
        total_rows=int(results.get("total_rows") or 0),
        training_rows=int(results.get("training_rows") or 0),
        test_rows=int(results.get("test_rows") or 0),
        successful_strategies=int(successful_runs or 0),
        failed_strategies=int(results.get("failed_runs") or 0),
        random_state=int(results.get("random_state") or 42),
        best_strategy=str(results.get("best_strategy") or ""),
        best_weighted_f1=float(
            results.get("best_weighted_f1") or 0.0
        ),
        original_weighted_f1=float(
            results.get("original_weighted_f1") or 0.0
        ),
        improvement=float(
            results.get("improvement") or 0.0
        ),
        evaluation_results=_json_safe(
            results.get("results", [])
        ),
    )

    return history


def _page_context(dataframe=None, filename="", error=""):
    """Build common page context for all evaluation modes."""
    return {
        "dataframe": dataframe,
        "filename": filename,
        "columns": (
            dataframe.columns.tolist()
            if dataframe is not None
            else []
        ),
        "error": error,
        "single_results": None,
        "repeated_results": None,
        "independent_results": None,
        "improvement_analysis": None,
        "evaluation_mode": "",
        "target_column": "",
        "repeats": 5,
    }


def _pdf_text(value):
    """Escape text before placing it inside a ReportLab Paragraph."""
    if value is None:
        return "—"

    text_value = str(value)

    replacements = {
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;",
    }

    for old, new in replacements.items():
        text_value = text_value.replace(old, new)

    return text_value


def _format_metric(value):
    """Format numeric metrics for the PDF."""
    if value is None:
        return "—"

    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def _build_evaluation_pdf(results, filename):
    """Create a PDF report from saved independent holdout results."""
    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        rightMargin=14 * mm,
        leftMargin=14 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
        title="Machine Learning Evaluation Report",
        author="Self-Evolving Data Repair Intelligence",
    )

    styles = getSampleStyleSheet()

    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            alignment=TA_CENTER,
            textColor=colors.HexColor("#17365d"),
            fontSize=19,
            leading=24,
            spaceAfter=8,
        )
    )

    styles.add(
        ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading2"],
            textColor=colors.HexColor("#17365d"),
            spaceBefore=12,
            spaceAfter=7,
        )
    )

    styles.add(
        ParagraphStyle(
            name="SmallCell",
            parent=styles["BodyText"],
            fontSize=7,
            leading=9,
        )
    )

    story = []

    story.append(
        Paragraph(
            "Self-Evolving Data Repair Intelligence",
            styles["ReportTitle"],
        )
    )

    story.append(
        Paragraph(
            "Machine Learning Independent Holdout Evaluation Report",
            styles["Heading2"],
        )
    )

    story.append(Spacer(1, 5 * mm))

    story.append(
        Paragraph(
            f"<b>Dataset:</b> {_pdf_text(filename)}",
            styles["BodyText"],
        )
    )

    story.append(
        Paragraph(
            f"<b>Target column:</b> "
            f"{_pdf_text(results.get('target_column'))}",
            styles["BodyText"],
        )
    )

    story.append(
        Paragraph(
            f"<b>Task:</b> {_pdf_text(results.get('task'))}",
            styles["BodyText"],
        )
    )

    story.append(Spacer(1, 3 * mm))

    details = [
        ["Evaluation detail", "Value"],
        ["Total rows", str(results.get("total_rows", "—"))],
        ["Training rows", str(results.get("training_rows", "—"))],
        ["Test rows", str(results.get("test_rows", "—"))],
        ["Successful strategies", str(results.get("successful_runs", "—"))],
        ["Failed strategies", str(results.get("failed_runs", "—"))],
        ["Random state", str(results.get("random_state", "—"))],
        ["Train/test split", "80% training / 20% testing"],
    ]

    details_table = Table(
        details,
        colWidths=[65 * mm, 55 * mm],
    )

    details_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365d")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
            ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f5f8fc")),
            ("PADDING", (0, 0), (-1, -1), 6),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ])
    )

    story.append(details_table)

    story.append(
        Paragraph(
            "Evaluation methodology",
            styles["SectionHeading"],
        )
    )

    story.append(
        Paragraph(
            "The dataset was divided into training and test sets using "
            "a fixed 80/20 split. Repair parameters were learned from "
            "training data only. The independent test set was kept "
            "separate from repair parameter learning and model fitting. "
            "The same holdout split was used to compare the strategies.",
            styles["BodyText"],
        )
    )

    excluded = results.get("excluded_identifier_columns") or []

    if excluded:
        story.append(Spacer(1, 2 * mm))
        story.append(
            Paragraph(
                "<b>Excluded identifier columns:</b> "
                + _pdf_text(", ".join(map(str, excluded))),
                styles["BodyText"],
            )
        )

    story.append(
        Paragraph(
            "Independent test performance by strategy",
            styles["SectionHeading"],
        )
    )

    performance_data = [[
        "Strategy",
        "Status",
        "Train rows",
        "Test rows",
        "Accuracy",
        "Precision",
        "Recall",
        "Weighted F1",
        "Error",
    ]]

    for result in results.get("results", []):
        performance_data.append([
            _pdf_text(result.get("strategy")),
            _pdf_text(result.get("status")),
            str(result.get("training_rows", "—")),
            str(result.get("test_rows", "—")),
            _format_metric(result.get("accuracy")),
            _format_metric(result.get("precision")),
            _format_metric(result.get("recall")),
            _format_metric(result.get("weighted_f1")),
            _pdf_text(result.get("error") or ""),
        ])

    performance_table = Table(
        performance_data,
        repeatRows=1,
        colWidths=[
            42 * mm,
            18 * mm,
            20 * mm,
            18 * mm,
            20 * mm,
            20 * mm,
            20 * mm,
            23 * mm,
            45 * mm,
        ],
    )

    performance_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365d")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
                colors.white,
                colors.HexColor("#f3f6fa"),
            ]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("PADDING", (0, 0), (-1, -1), 5),
        ])
    )

    story.append(performance_table)

    story.append(
        Paragraph(
            "Best independent holdout result",
            styles["SectionHeading"],
        )
    )

    best_data = [
        ["Best strategy", "Weighted F1", "Original weighted F1", "Difference"],
        [
            _pdf_text(results.get("best_strategy")),
            _format_metric(results.get("best_weighted_f1")),
            _format_metric(results.get("original_weighted_f1")),
            _format_metric(results.get("improvement")),
        ],
    ]

    best_table = Table(
        best_data,
        colWidths=[65 * mm, 40 * mm, 48 * mm, 40 * mm],
    )

    best_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#287547")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
            ("PADDING", (0, 0), (-1, -1), 6),
        ])
    )

    story.append(best_table)

    confusion_results = [
        result
        for result in results.get("results", [])
        if result.get("status") == "Success"
        and result.get("confusion_matrix")
    ]

    if confusion_results:
        story.append(PageBreak())

        story.append(
            Paragraph(
                "Confusion matrices",
                styles["SectionHeading"],
            )
        )

        story.append(
            Paragraph(
                "Rows represent actual classes and columns represent "
                "predicted classes. Class ordering follows the evaluator's "
                "class ordering.",
                styles["BodyText"],
            )
        )

        for result in confusion_results:
            story.append(Spacer(1, 4 * mm))
            story.append(
                Paragraph(
                    _pdf_text(result.get("strategy")),
                    styles["Heading3"],
                )
            )

            matrix = result.get("confusion_matrix") or []

            matrix_data = [
                [str(value) for value in matrix_row]
                for matrix_row in matrix
            ]

            if matrix_data:
                matrix_table = Table(
                    matrix_data,
                    hAlign="LEFT",
                )

                matrix_table.setStyle(
                    TableStyle([
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#94a3b8")),
                        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f3f6fa")),
                        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                        ("PADDING", (0, 0), (-1, -1), 7),
                    ])
                )

                story.append(matrix_table)

    story.append(Spacer(1, 8 * mm))

    story.append(
        Paragraph(
            "<b>Interpretation:</b> A higher accuracy or weighted F1 score "
            "indicates better classification performance on this holdout "
            "test set. A small difference does not guarantee that the same "
            "strategy will perform better on other datasets or splits.",
            styles["BodyText"],
        )
    )

    story.append(Spacer(1, 4 * mm))

    story.append(
        Paragraph(
            "Generated by Self-Evolving Data Repair Intelligence.",
            styles["Italic"],
        )
    )

    document.build(story)

    pdf = buffer.getvalue()
    buffer.close()

    return pdf


@require_http_methods(["GET", "POST"])
def ml_evaluation_page(request):
    """Upload data and run single, repeated, or independent evaluation."""
    token = request.session.get("ml_evaluation_token", "")
    filename = request.session.get("ml_evaluation_filename", "")

    dataframe = _read_saved_dataset(token)

    context = _page_context(
        dataframe=dataframe,
        filename=filename,
    )

    if request.method == "POST":
        action = request.POST.get("action", "upload")

        if action == "upload":
            uploaded_file = request.FILES.get("dataset_file")

            if not uploaded_file:
                context["error"] = "Choose a dataset file to upload."

                return render(
                    request,
                    "analyzer/ml_evaluation.html",
                    context,
                )

            try:
                token, dataframe = _save_uploaded_dataset(uploaded_file)

                request.session["ml_evaluation_token"] = token
                request.session["ml_evaluation_filename"] = uploaded_file.name
                request.session.pop("ml_independent_report", None)
                request.session.modified = True

                context = _page_context(
                    dataframe=dataframe,
                    filename=uploaded_file.name,
                )

            except Exception as exc:
                context["error"] = str(exc)

            return render(
                request,
                "analyzer/ml_evaluation.html",
                context,
            )

        if dataframe is None:
            context["error"] = (
                "Your uploaded dataset could not be found. "
                "Please upload it again."
            )

            return render(
                request,
                "analyzer/ml_evaluation.html",
                context,
            )

        target_column = request.POST.get(
            "target_column",
            "",
        ).strip()

        context["target_column"] = target_column

        if target_column not in dataframe.columns:
            context["error"] = "Select a valid target column."

            return render(
                request,
                "analyzer/ml_evaluation.html",
                context,
            )

        try:
            if action == "evaluate":
                context["single_results"] = evaluate_repair_strategies(
                    dataframe,
                    target_column,
                )

                context["evaluation_mode"] = "single"

            elif action == "evaluate_repeated":
                repeats_text = request.POST.get(
                    "repeats",
                    "5",
                ).strip()

                try:
                    repeats = int(repeats_text)
                except ValueError as exc:
                    raise ValueError(
                        "Repetitions must be a whole number."
                    ) from exc

                if not 2 <= repeats <= 30:
                    raise ValueError(
                        "Choose between 2 and 30 repetitions."
                    )

                context["repeats"] = repeats

                repeated_results = evaluate_repair_strategies_repeated(
                    dataframe,
                    target_column,
                    repeats=repeats,
                )

                context["repeated_results"] = repeated_results

                context["improvement_analysis"] = {
                    "comparison_metric": repeated_results.get(
                        "comparison_metric"
                    ),
                    "baseline_value": repeated_results.get(
                        "baseline_value"
                    ),
                    "message": repeated_results.get(
                        "improvement_message",
                        "",
                    ),
                    "best_result": repeated_results.get(
                        "best_improvement_result"
                    ),
                    "strategies": repeated_results.get(
                        "summary",
                        [],
                    ),
                }

                context["evaluation_mode"] = "repeated"

            elif action == "evaluate_independent":
                independent_results = evaluate_independent_holdout(
                    dataframe,
                    target_column,
                )

                context["independent_results"] = independent_results
                context["evaluation_mode"] = "independent"

                # Preserve the existing PDF and CSV session data.
                request.session["ml_independent_report"] = _json_safe(
                    independent_results
                )
                request.session["ml_independent_report_filename"] = filename
                request.session.modified = True

                # NEW: Save the completed evaluation in the database.
                history_record = _save_ml_evaluation_history(
                    independent_results,
                    filename,
                )

                if history_record:
                    context["history_saved"] = True

            else:
                context["error"] = "Unknown evaluation action."

        except Exception as exc:
            context["error"] = str(exc)

    return render(
        request,
        "analyzer/ml_evaluation.html",
        context,
    )


@require_http_methods(["GET"])
def download_ml_evaluation_report(request):
    """Download the most recent independent holdout evaluation as a PDF."""
    results = request.session.get("ml_independent_report")
    filename = request.session.get(
        "ml_independent_report_filename",
        "uploaded_dataset.csv",
    )

    if not results:
        return HttpResponse(
            "Please run Independent Holdout Evaluation before downloading the report.",
            status=400,
            content_type="text/plain",
        )

    try:
        pdf_content = _build_evaluation_pdf(results, filename)

        response = HttpResponse(
            pdf_content,
            content_type="application/pdf",
        )

        response["Content-Disposition"] = (
            'attachment; filename="ml_independent_evaluation_report.pdf"'
        )

        return response

    except Exception as exc:
        return HttpResponse(
            f"Could not generate the PDF report: {exc}",
            status=500,
            content_type="text/plain",
        )
