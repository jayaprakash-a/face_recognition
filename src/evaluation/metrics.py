"""
Metrics computation module for face recognition evaluation.

This module provides functions to compute various classification metrics
including accuracy, precision, recall, F1-score, and confusion matrix.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix as sklearn_confusion_matrix,
    classification_report
)


def compute_accuracy(
    y_true: Union[np.ndarray, List],
    y_pred: Union[np.ndarray, List]
) -> float:
    """
    Compute classification accuracy.
    
    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
    
    Returns:
        Accuracy score between 0 and 1.
    
    Example:
        >>> y_true = [0, 1, 2, 0, 1, 2]
        >>> y_pred = [0, 2, 1, 0, 1, 2]
        >>> compute_accuracy(y_true, y_pred)
        0.6666666666666666
    """
    return accuracy_score(y_true, y_pred)


def compute_precision(
    y_true: Union[np.ndarray, List],
    y_pred: Union[np.ndarray, List],
    average: str = 'weighted',
    zero_division: Union[str, float] = 0
) -> float:
    """
    Compute precision score.
    
    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        average: Averaging strategy ('micro', 'macro', 'weighted', 'binary').
        zero_division: Value to return when there is a zero division.
    
    Returns:
        Precision score.
    
    Example:
        >>> y_true = [0, 1, 2, 0, 1, 2]
        >>> y_pred = [0, 2, 1, 0, 1, 2]
        >>> compute_precision(y_true, y_pred, average='macro')
        0.6666666666666666
    """
    return precision_score(y_true, y_pred, average=average, zero_division=zero_division)


def compute_recall(
    y_true: Union[np.ndarray, List],
    y_pred: Union[np.ndarray, List],
    average: str = 'weighted',
    zero_division: Union[str, float] = 0
) -> float:
    """
    Compute recall score.
    
    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        average: Averaging strategy ('micro', 'macro', 'weighted', 'binary').
        zero_division: Value to return when there is a zero division.
    
    Returns:
        Recall score.
    
    Example:
        >>> y_true = [0, 1, 2, 0, 1, 2]
        >>> y_pred = [0, 2, 1, 0, 1, 2]
        >>> compute_recall(y_true, y_pred, average='macro')
        0.6666666666666666
    """
    return recall_score(y_true, y_pred, average=average, zero_division=zero_division)


def compute_f1_score(
    y_true: Union[np.ndarray, List],
    y_pred: Union[np.ndarray, List],
    average: str = 'weighted',
    zero_division: Union[str, float] = 0
) -> float:
    """
    Compute F1 score.
    
    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        average: Averaging strategy ('micro', 'macro', 'weighted', 'binary').
        zero_division: Value to return when there is a zero division.
    
    Returns:
        F1 score.
    
    Example:
        >>> y_true = [0, 1, 2, 0, 1, 2]
        >>> y_pred = [0, 2, 1, 0, 1, 2]
        >>> compute_f1_score(y_true, y_pred, average='macro')
        0.6666666666666666
    """
    return f1_score(y_true, y_pred, average=average, zero_division=zero_division)


def compute_confusion_matrix(
    y_true: Union[np.ndarray, List],
    y_pred: Union[np.ndarray, List],
    labels: Optional[List] = None,
    normalize: Optional[str] = None
) -> np.ndarray:
    """
    Compute confusion matrix.
    
    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        labels: List of label values to include in the matrix.
        normalize: Normalize confusion matrix ('true', 'pred', 'all', or None).
    
    Returns:
        Confusion matrix as numpy array.
    
    Example:
        >>> y_true = [0, 1, 2, 0, 1, 2]
        >>> y_pred = [0, 2, 1, 0, 1, 2]
        >>> compute_confusion_matrix(y_true, y_pred)
        array([[2, 0, 0],
               [0, 1, 1],
               [0, 1, 1]])
    """
    return sklearn_confusion_matrix(y_true, y_pred, labels=labels, normalize=normalize)


def compute_all_metrics(
    y_true: Union[np.ndarray, List],
    y_pred: Union[np.ndarray, List],
    average: str = 'weighted',
    labels: Optional[List] = None,
    target_names: Optional[List[str]] = None
) -> Dict[str, Union[float, np.ndarray, str]]:
    """
    Compute all classification metrics at once.
    
    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        average: Averaging strategy for precision/recall/F1.
        labels: List of label values to include.
        target_names: Display names for target classes (for report).
    
    Returns:
        Dictionary containing all metrics:
        - accuracy: Overall accuracy
        - precision: Precision score
        - recall: Recall score
        - f1_score: F1 score
        - confusion_matrix: Confusion matrix
        - classification_report: Detailed text report
    
    Example:
        >>> y_true = [0, 1, 2, 0, 1, 2]
        >>> y_pred = [0, 2, 1, 0, 1, 2]
        >>> metrics = compute_all_metrics(y_true, y_pred, average='macro')
        >>> print(f"Accuracy: {metrics['accuracy']:.3f}")
        Accuracy: 0.667
    """
    metrics = {
        'accuracy': compute_accuracy(y_true, y_pred),
        'precision': compute_precision(y_true, y_pred, average=average),
        'recall': compute_recall(y_true, y_pred, average=average),
        'f1_score': compute_f1_score(y_true, y_pred, average=average),
        'confusion_matrix': compute_confusion_matrix(y_true, y_pred, labels=labels),
        'classification_report': classification_report(
            y_true, y_pred, labels=labels, target_names=target_names, zero_division=0
        )
    }
    
    return metrics


def print_metrics_report(
    metrics: Dict[str, Union[float, np.ndarray, str]],
    title: str = "Classification Metrics"
) -> None:
    """
    Print a formatted metrics report.
    
    Args:
        metrics: Dictionary of metrics from compute_all_metrics.
        title: Title for the report.
    
    Example:
        >>> y_true = [0, 1, 2, 0, 1, 2]
        >>> y_pred = [0, 2, 1, 0, 1, 2]
        >>> metrics = compute_all_metrics(y_true, y_pred)
        >>> print_metrics_report(metrics)
        ================================================================================
        Classification Metrics
        ================================================================================
        Accuracy:  0.6667
        Precision: 0.6667
        Recall:    0.6667
        F1 Score:  0.6667
        ...
    """
    print("=" * 80)
    print(title)
    print("=" * 80)
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1_score']:.4f}")
    print("\nConfusion Matrix:")
    print(metrics['confusion_matrix'])
    print("\nClassification Report:")
    print(metrics['classification_report'])
    print("=" * 80)


def compute_per_class_metrics(
    y_true: Union[np.ndarray, List],
    y_pred: Union[np.ndarray, List],
    labels: Optional[List] = None,
    target_names: Optional[List[str]] = None
) -> Dict[str, Dict[str, float]]:
    """
    Compute metrics for each class separately.
    
    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        labels: List of label values.
        target_names: Display names for classes.
    
    Returns:
        Dictionary mapping class names to their metrics.
    
    Example:
        >>> y_true = [0, 1, 2, 0, 1, 2]
        >>> y_pred = [0, 2, 1, 0, 1, 2]
        >>> metrics = compute_per_class_metrics(y_true, y_pred)
        >>> print(metrics)
        {0: {'precision': 1.0, 'recall': 1.0, 'f1_score': 1.0}, ...}
    """
    # Get precision, recall, f1 for each class
    precision = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    recall = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    
    # Determine class labels
    if labels is None:
        unique_labels = sorted(set(y_true) | set(y_pred))
    else:
        unique_labels = labels
    
    # Create class names
    if target_names is None:
        class_names = [str(label) for label in unique_labels]
    else:
        class_names = target_names
    
    # Build per-class metrics dictionary
    per_class_metrics = {}
    for i, (label, name) in enumerate(zip(unique_labels, class_names)):
        per_class_metrics[name] = {
            'label': label,
            'precision': float(precision[i]),
            'recall': float(recall[i]),
            'f1_score': float(f1[i])
        }
    
    return per_class_metrics
