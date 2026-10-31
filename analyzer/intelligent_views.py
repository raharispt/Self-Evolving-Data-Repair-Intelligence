
import traceback
import uuid

import pandas as pd
from django.shortcuts import render
from django.urls import reverse

from .intelligent_recommendation import generate_recommendation
from .repair_engine import repair_dataset
from .ml_views import _evaluation_directory
from .views import (
    _read_uploaded_dataset,
    _media_directory,
    _download_generated_csv,
)


def intelligent_recommendation_page(request):
    """
    Analyze an uploaded dataset, recommend the best repair strategy,
    save the repaired dataset, and prepare the original dataset
    for the ML Evaluation page.
    """

    context = {
        "error": None,
        "analyzed": False,
        "result": None,
        "filename": "",
        "download_url": None,
        "repair_report": None,
    }

    if request.method != "POST":
        return render(
            request,
            "analyzer/intelligent_recommendation.html",
            context,
        )

    uploaded_file = request.FILES.get("dataset")

    if uploaded_file is None:
        context["error"] = "Please select a dataset file."
        return render(
            request,
            "analyzer/intelligent_recommendation.html",
            context,
        )

    try:
        # Read and validate the original uploaded dataset.
        dataframe = _read_uploaded_dataset(uploaded_file)

        # Analyze the original dataset.
        result = generate_recommendation(
            dataframe.copy(deep=True)
        )

        # Identify the recommended repair strategy.
        recommended = result["recommended_strategy"]
        strategy_key = recommended["strategy_key"]

        # Apply the recommended strategy to a fresh copy.
        repaired_dataframe, repair_report = repair_dataset(
            dataframe.copy(deep=True),
            strategy_key,
        )

        # Save the recommended repaired dataset.
        output_directory = (
            _media_directory() / "intelligent_repaired_datasets"
        )
        output_directory.mkdir(parents=True, exist_ok=True)

        generated_filename = f"{uuid.uuid4().hex}.csv"
        output_path = output_directory / generated_filename

        repaired_dataframe.to_csv(
            output_path,
            index=False,
            encoding="utf-8-sig",
        )

        # Save the ORIGINAL dataset for the ML Evaluation page.
        evaluation_token = uuid.uuid4().hex
        evaluation_path = (
            _evaluation_directory() / f"{evaluation_token}.csv"
        )

        dataframe.to_csv(
            evaluation_path,
            index=False,
            encoding="utf-8-sig",
        )

        # Store the original dataset reference in the user's session.
        request.session["ml_evaluation_token"] = evaluation_token
        request.session["ml_evaluation_filename"] = uploaded_file.name
        request.session.modified = True

        # Generate the repaired dataset download URL.
        download_url = reverse(
            "analyzer:download_intelligent_repaired_dataset",
            kwargs={"filename": generated_filename},
        )

        context.update({
            "analyzed": True,
            "result": result,
            "filename": uploaded_file.name,
            "download_url": download_url,
            "repair_report": repair_report,
        })

    except (
        ValueError,
        pd.errors.ParserError,
        UnicodeDecodeError,
    ) as exc:
        context["error"] = str(exc)

    except Exception as exc:
        traceback.print_exc()
        context["error"] = (
            f"Recommendation error: {type(exc).__name__}: {exc}"
        )

    return render(
        request,
        "analyzer/intelligent_recommendation.html",
        context,
    )


def download_intelligent_repaired_dataset(request, filename):
    """Download the generated recommended repaired CSV."""

    return _download_generated_csv(
        filename,
        "intelligent_repaired_datasets",
        "recommended_repaired_dataset.csv",
    )
