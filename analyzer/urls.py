
from django.urls import path

from . import views
from . import ml_views
from . import ml_csv_export
from . import intelligent_views

app_name = "analyzer"

urlpatterns = [
    path("", views.home, name="home"),

    path(
        "upload/",
        views.upload_dataset,
        name="upload_dataset",
    ),

    path(
        "damage-simulation/",
        views.damage_simulation_page,
        name="damage_simulation",
    ),

    path(
        "download-damaged/<str:filename>/",
        views.download_damaged_dataset,
        name="download_damaged_dataset",
    ),

    path(
        "repair/",
        views.repair_page,
        name="repair_page",
    ),

    path(
        "download-repaired/<str:filename>/",
        views.download_repaired_dataset,
        name="download_repaired_dataset",
    ),

    path(
        "repair-comparison/",
        views.repair_comparison_page,
        name="repair_comparison",
    ),

    path(
        "download-repair-comparison/<str:filename>/",
        views.download_repair_comparison_dataset,
        name="download_repair_comparison_dataset",
    ),

    path(
        "download-repair-comparison-report/<str:filename>/",
        views.download_repair_comparison_report,
        name="download_repair_comparison_report",
    ),

    path(
        "ml-evaluation/",
        ml_views.ml_evaluation_page,
        name="ml_evaluation",
    ),

    path(
        "download-ml-evaluation-report/",
        ml_views.download_ml_evaluation_report,
        name="download_ml_evaluation_report",
    ),

    path(
        "download-ml-evaluation-csv/",
        ml_csv_export.download_ml_evaluation_csv,
        name="download_ml_evaluation_csv",
    ),

    path(
        "intelligent-recommendation/",
        intelligent_views.intelligent_recommendation_page,
        name="intelligent_recommendation",
    ),

    path(
        "download-intelligent-repaired/<str:filename>/",
        intelligent_views.download_intelligent_repaired_dataset,
        name="download_intelligent_repaired_dataset",
    ),
]
