
from django.db import models


class MLEvaluationHistory(models.Model):
    """
    Stores each independent holdout machine learning evaluation.
    """

    dataset_name = models.CharField(max_length=255)

    target_column = models.CharField(max_length=255)

    task = models.CharField(max_length=50)

    total_rows = models.PositiveIntegerField(default=0)

    training_rows = models.PositiveIntegerField(default=0)

    test_rows = models.PositiveIntegerField(default=0)

    successful_strategies = models.PositiveIntegerField(default=0)

    failed_strategies = models.PositiveIntegerField(default=0)

    random_state = models.IntegerField(default=42)

    best_strategy = models.CharField(
        max_length=255,
        blank=True,
        default=""
    )

    best_weighted_f1 = models.FloatField(default=0.0)

    original_weighted_f1 = models.FloatField(default=0.0)

    improvement = models.FloatField(default=0.0)

    evaluation_results = models.JSONField(default=list, blank=True)

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        verbose_name = "ML Evaluation History"
        verbose_name_plural = "ML Evaluation Histories"

    def __str__(self):
        return f"{self.dataset_name} - {self.best_strategy}"
