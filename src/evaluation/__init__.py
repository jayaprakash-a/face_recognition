"""
Evaluation module for face recognition model.

This module provides:
- Metrics computation (accuracy, precision, recall, F1, confusion matrix)
- Model evaluation scripts
- Visualization utilities
"""

from .metrics import (
    compute_accuracy,
    compute_precision,
    compute_recall,
    compute_f1_score,
    compute_confusion_matrix,
    compute_all_metrics,
    print_metrics_report
)

__all__ = [
    'compute_accuracy',
    'compute_precision',
    'compute_recall',
    'compute_f1_score',
    'compute_confusion_matrix',
    'compute_all_metrics',
    'print_metrics_report'
]
