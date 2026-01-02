"""
Visualization utilities for model evaluation.

This module provides functions to create visualizations for model performance,
including confusion matrices, ROC curves, and other evaluation plots.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Optional, Dict
from sklearn.metrics import roc_curve, auc, RocCurveDisplay
from sklearn.preprocessing import label_binarize


def plot_confusion_matrix(
    confusion_matrix: np.ndarray,
    class_names: Optional[List[str]] = None,
    title: str = "Confusion Matrix",
    save_path: Optional[str] = None,
    normalize: bool = False,
    cmap: str = 'Blues',
    figsize: tuple = (10, 8)
) -> plt.Figure:
    """
    Plot confusion matrix as a heatmap.
    
    Args:
        confusion_matrix: Confusion matrix array.
        class_names: Names of classes for axis labels.
        title: Plot title.
        save_path: Path to save figure (if None, will not save).
        normalize: Whether to normalize the confusion matrix.
        cmap: Matplotlib colormap name.
        figsize: Figure size (width, height).
    
    Returns:
        Matplotlib figure object.
    
    Example:
        >>> cm = np.array([[50, 2], [3, 45]])
        >>> fig = plot_confusion_matrix(cm, class_names=['Class 0', 'Class 1'])
    """
    if normalize:
        confusion_matrix = confusion_matrix.astype('float') / confusion_matrix.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
    else:
        fmt = 'd'
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create heatmap
    sns.heatmap(
        confusion_matrix,
        annot=True,
        fmt=fmt,
        cmap=cmap,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax
    )
    
    # Set labels
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_title(title, fontsize=14, pad=20)
    
    # Set tick labels
    if class_names is not None:
        ax.set_xticklabels(class_names, rotation=45, ha='right')
        ax.set_yticklabels(class_names, rotation=0)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to: {save_path}")
    
    return fig


def plot_roc_curve(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    class_names: Optional[List[str]] = None,
    title: str = "ROC Curves",
    save_path: Optional[str] = None,
    figsize: tuple = (10, 8)
) -> plt.Figure:
    """
    Plot ROC curves for multi-class classification.
    
    Args:
        y_true: True labels.
        y_probs: Predicted probabilities (n_samples, n_classes).
        class_names: Names of classes.
        title: Plot title.
        save_path: Path to save figure.
        figsize: Figure size.
    
    Returns:
        Matplotlib figure object.
    
    Example:
        >>> y_true = np.array([0, 1, 2, 0, 1, 2])
        >>> y_probs = np.random.rand(6, 3)
        >>> fig = plot_roc_curve(y_true, y_probs)
    """
    # Get number of classes
    n_classes = y_probs.shape[1]
    
    # Binarize labels
    y_true_bin = label_binarize(y_true, classes=range(n_classes))
    
    # Compute ROC curve and AUC for each class
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    
    # Compute micro-average ROC curve
    fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(), y_probs.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
    
    # Plot
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot ROC curve for each class
    colors = plt.cm.get_cmap('tab10')(np.linspace(0, 1, n_classes))
    
    for i, color in zip(range(n_classes), colors):
        class_name = class_names[i] if class_names else f"Class {i}"
        ax.plot(
            fpr[i], tpr[i],
            color=color,
            lw=2,
            label=f'{class_name} (AUC = {roc_auc[i]:.2f})'
        )
    
    # Plot micro-average ROC curve
    ax.plot(
        fpr["micro"], tpr["micro"],
        color='deeppink',
        linestyle='--',
        lw=2,
        label=f'Micro-average (AUC = {roc_auc["micro"]:.2f})'
    )
    
    # Plot diagonal
    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random Classifier')
    
    # Styling
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(title, fontsize=14, pad=20)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ROC curves saved to: {save_path}")
    
    return fig


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    class_names: Optional[List[str]] = None,
    title: str = "Precision-Recall Curves",
    save_path: Optional[str] = None,
    figsize: tuple = (10, 8)
) -> plt.Figure:
    """
    Plot precision-recall curves for multi-class classification.
    
    Args:
        y_true: True labels.
        y_probs: Predicted probabilities (n_samples, n_classes).
        class_names: Names of classes.
        title: Plot title.
        save_path: Path to save figure.
        figsize: Figure size.
    
    Returns:
        Matplotlib figure object.
    """
    from sklearn.metrics import precision_recall_curve, average_precision_score
    
    # Get number of classes
    n_classes = y_probs.shape[1]
    
    # Binarize labels
    y_true_bin = label_binarize(y_true, classes=range(n_classes))
    
    # Compute precision-recall curve for each class
    precision = dict()
    recall = dict()
    avg_precision = dict()
    
    for i in range(n_classes):
        precision[i], recall[i], _ = precision_recall_curve(y_true_bin[:, i], y_probs[:, i])
        avg_precision[i] = average_precision_score(y_true_bin[:, i], y_probs[:, i])
    
    # Compute micro-average
    precision["micro"], recall["micro"], _ = precision_recall_curve(
        y_true_bin.ravel(), y_probs.ravel()
    )
    avg_precision["micro"] = average_precision_score(y_true_bin, y_probs, average="micro")
    
    # Plot
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = plt.cm.get_cmap('tab10')(np.linspace(0, 1, n_classes))
    
    for i, color in zip(range(n_classes), colors):
        class_name = class_names[i] if class_names else f"Class {i}"
        ax.plot(
            recall[i], precision[i],
            color=color,
            lw=2,
            label=f'{class_name} (AP = {avg_precision[i]:.2f})'
        )
    
    # Plot micro-average
    ax.plot(
        recall["micro"], precision["micro"],
        color='deeppink',
        linestyle='--',
        lw=2,
        label=f'Micro-average (AP = {avg_precision["micro"]:.2f})'
    )
    
    # Styling
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title(title, fontsize=14, pad=20)
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Precision-Recall curves saved to: {save_path}")
    
    return fig


def plot_class_distribution(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
    title: str = "Class Distribution",
    save_path: Optional[str] = None,
    figsize: tuple = (12, 5)
) -> plt.Figure:
    """
    Plot distribution of true vs predicted classes.
    
    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        class_names: Names of classes.
        title: Plot title.
        save_path: Path to save figure.
        figsize: Figure size.
    
    Returns:
        Matplotlib figure object.
    """
    unique_classes = sorted(set(y_true) | set(y_pred))
    
    if class_names is None:
        class_names = [str(c) for c in unique_classes]
    
    # Count occurrences
    true_counts = np.bincount(y_true, minlength=len(unique_classes))
    pred_counts = np.bincount(y_pred, minlength=len(unique_classes))
    
    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    x = np.arange(len(unique_classes))
    width = 0.35
    
    # True distribution
    ax1.bar(x, true_counts, width, label='True', color='steelblue', alpha=0.8)
    ax1.set_xlabel('Class', fontsize=11)
    ax1.set_ylabel('Count', fontsize=11)
    ax1.set_title('True Class Distribution', fontsize=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(class_names, rotation=45, ha='right')
    ax1.grid(axis='y', alpha=0.3)
    
    # Predicted distribution
    ax2.bar(x, pred_counts, width, label='Predicted', color='coral', alpha=0.8)
    ax2.set_xlabel('Class', fontsize=11)
    ax2.set_ylabel('Count', fontsize=11)
    ax2.set_title('Predicted Class Distribution', fontsize=12)
    ax2.set_xticks(x)
    ax2.set_xticklabels(class_names, rotation=45, ha='right')
    ax2.grid(axis='y', alpha=0.3)
    
    fig.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Class distribution plot saved to: {save_path}")
    
    return fig


def create_evaluation_plots(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
    confusion_matrix: np.ndarray,
    class_names: Optional[List[str]] = None,
    output_dir: str = 'logs/evaluation'
) -> Dict[str, plt.Figure]:
    """
    Create all evaluation plots and save to directory.
    
    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        y_probs: Prediction probabilities.
        confusion_matrix: Confusion matrix.
        class_names: Names of classes.
        output_dir: Directory to save plots.
    
    Returns:
        Dictionary of figure objects.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    figures = {}
    
    # Confusion matrix
    print("Creating confusion matrix plot...")
    figures['confusion_matrix'] = plot_confusion_matrix(
        confusion_matrix,
        class_names=class_names,
        save_path=os.path.join(output_dir, 'confusion_matrix.png')
    )
    
    # Normalized confusion matrix
    print("Creating normalized confusion matrix plot...")
    figures['confusion_matrix_normalized'] = plot_confusion_matrix(
        confusion_matrix,
        class_names=class_names,
        title="Confusion Matrix (Normalized)",
        normalize=True,
        save_path=os.path.join(output_dir, 'confusion_matrix_normalized.png')
    )
    
    # ROC curves
    if y_probs.shape[1] > 1:  # Multi-class
        print("Creating ROC curves...")
        figures['roc_curves'] = plot_roc_curve(
            y_true,
            y_probs,
            class_names=class_names,
            save_path=os.path.join(output_dir, 'roc_curves.png')
        )
        
        # Precision-Recall curves
        print("Creating precision-recall curves...")
        figures['pr_curves'] = plot_precision_recall_curve(
            y_true,
            y_probs,
            class_names=class_names,
            save_path=os.path.join(output_dir, 'precision_recall_curves.png')
        )
    
    # Class distribution
    print("Creating class distribution plot...")
    figures['class_distribution'] = plot_class_distribution(
        y_true,
        y_pred,
        class_names=class_names,
        save_path=os.path.join(output_dir, 'class_distribution.png')
    )
    
    print(f"\nAll plots saved to: {output_dir}")
    
    # Close all figures to free memory
    for fig in figures.values():
        plt.close(fig)
    
    return figures
