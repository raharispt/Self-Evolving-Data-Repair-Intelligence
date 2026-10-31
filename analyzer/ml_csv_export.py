import csv

from django.http import HttpResponse
from django.views.decorators.http import require_http_methods


@require_http_methods(["GET"])
def download_ml_evaluation_csv(request):
    """
    Download the latest independent holdout evaluation results as CSV.
    Results are retrieved from the current user's Django session.
    """

    results = request.session.get("ml_independent_report")

    if not results:
        return HttpResponse(
            "Please run Independent Holdout Evaluation before downloading.",
            status=400,
            content_type="text/plain",
        )

    strategy_results = results.get("results", [])

    if not strategy_results:
        return HttpResponse(
            "No evaluation results are available to export.",
            status=400,
            content_type="text/plain",
        )

    response = HttpResponse(
        content_type="text/csv; charset=utf-8",
    )
    response["Content-Disposition"] = (
        'attachment; filename="ml_independent_evaluation_results.csv"'
    )

    writer = csv.writer(response)

    # Dataset and evaluation information
    writer.writerow(["SELF-EVOLVING DATA REPAIR INTELLIGENCE"])
    writer.writerow(["Independent Holdout Evaluation Results"])
    writer.writerow([])

    writer.writerow(["Dataset", request.session.get(
        "ml_independent_report_filename",
        "uploaded_dataset.csv",
    )])
    writer.writerow(["Target Column", results.get("target_column", "")])
    writer.writerow(["Task", results.get("task", "")])
    writer.writerow(["Total Rows", results.get("total_rows", "")])
    writer.writerow(["Training Rows", results.get("training_rows", "")])
    writer.writerow(["Test Rows", results.get("test_rows", "")])
    writer.writerow(["Successful Strategies", results.get("successful_runs", "")])
    writer.writerow(["Failed Strategies", results.get("failed_runs", "")])
    writer.writerow(["Random State", results.get("random_state", "")])

    excluded = results.get("excluded_identifier_columns") or []
    writer.writerow([
        "Excluded Identifier Columns",
        ", ".join(map(str, excluded)),
    ])

    writer.writerow([])

    # Strategy comparison table
    writer.writerow([
        "Strategy",
        "Status",
        "Training Rows",
        "Test Rows",
        "Accuracy",
        "Precision",
        "Recall",
        "Weighted F1",
        "Error",
    ])

    for item in strategy_results:
        writer.writerow([
            item.get("strategy", ""),
            item.get("status", ""),
            item.get("training_rows", ""),
            item.get("test_rows", ""),
            item.get("accuracy", ""),
            item.get("precision", ""),
            item.get("recall", ""),
            item.get("weighted_f1", ""),
            item.get("error", ""),
        ])

    writer.writerow([])

    # Best strategy summary
    writer.writerow(["Best Strategy", results.get("best_strategy", "")])
    writer.writerow([
        "Best Weighted F1",
        results.get("best_weighted_f1", ""),
    ])
    writer.writerow([
        "Original Weighted F1",
        results.get("original_weighted_f1", ""),
    ])
    writer.writerow([
        "Improvement",
        results.get("improvement", ""),
    ])

    return response