"""
Unit tests for evaluation metrics module.
"""

import unittest
import numpy as np
from src.evaluation.metrics import (
    compute_accuracy,
    compute_precision,
    compute_recall,
    compute_f1_score,
    compute_confusion_matrix,
    compute_all_metrics,
    compute_per_class_metrics,
    print_metrics_report
)


class TestComputeAccuracy(unittest.TestCase):
    """Test accuracy computation."""
    
    def test_perfect_accuracy(self):
        """Test accuracy with perfect predictions."""
        y_true = [0, 1, 2, 0, 1, 2]
        y_pred = [0, 1, 2, 0, 1, 2]
        accuracy = compute_accuracy(y_true, y_pred)
        self.assertEqual(accuracy, 1.0)
    
    def test_zero_accuracy(self):
        """Test accuracy with all wrong predictions."""
        y_true = [0, 0, 0, 0]
        y_pred = [1, 1, 1, 1]
        accuracy = compute_accuracy(y_true, y_pred)
        self.assertEqual(accuracy, 0.0)
    
    def test_partial_accuracy(self):
        """Test accuracy with partial correctness."""
        y_true = [0, 1, 2, 0, 1, 2]
        y_pred = [0, 2, 1, 0, 1, 2]
        accuracy = compute_accuracy(y_true, y_pred)
        self.assertAlmostEqual(accuracy, 4/6, places=5)
    
    def test_numpy_arrays(self):
        """Test accuracy with numpy arrays."""
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 0, 1, 2])
        accuracy = compute_accuracy(y_true, y_pred)
        self.assertEqual(accuracy, 1.0)


class TestComputePrecision(unittest.TestCase):
    """Test precision computation."""
    
    def test_perfect_precision(self):
        """Test precision with perfect predictions."""
        y_true = [0, 1, 2, 0, 1, 2]
        y_pred = [0, 1, 2, 0, 1, 2]
        precision = compute_precision(y_true, y_pred, average='macro')
        self.assertEqual(precision, 1.0)
    
    def test_binary_precision(self):
        """Test precision for binary classification."""
        y_true = [0, 0, 1, 1]
        y_pred = [0, 1, 1, 1]
        precision = compute_precision(y_true, y_pred, average='binary')
        # TP=2, FP=1, Precision = 2/3
        self.assertAlmostEqual(precision, 2/3, places=5)
    
    def test_weighted_average(self):
        """Test weighted average precision."""
        y_true = [0, 1, 2, 0, 1, 2]
        y_pred = [0, 2, 1, 0, 1, 2]
        precision = compute_precision(y_true, y_pred, average='weighted')
        self.assertGreater(precision, 0.0)
        self.assertLessEqual(precision, 1.0)
    
    def test_zero_division_handling(self):
        """Test zero division handling."""
        y_true = [0, 0, 0]
        y_pred = [1, 1, 1]
        precision = compute_precision(y_true, y_pred, average='macro', zero_division=0)
        # No true positives for any class
        self.assertEqual(precision, 0.0)


class TestComputeRecall(unittest.TestCase):
    """Test recall computation."""
    
    def test_perfect_recall(self):
        """Test recall with perfect predictions."""
        y_true = [0, 1, 2, 0, 1, 2]
        y_pred = [0, 1, 2, 0, 1, 2]
        recall = compute_recall(y_true, y_pred, average='macro')
        self.assertEqual(recall, 1.0)
    
    def test_binary_recall(self):
        """Test recall for binary classification."""
        y_true = [0, 0, 1, 1]
        y_pred = [0, 0, 0, 1]
        recall = compute_recall(y_true, y_pred, average='binary')
        # TP=1, FN=1, Recall = 1/2
        self.assertAlmostEqual(recall, 0.5, places=5)
    
    def test_weighted_average(self):
        """Test weighted average recall."""
        y_true = [0, 1, 2, 0, 1, 2]
        y_pred = [0, 2, 1, 0, 1, 2]
        recall = compute_recall(y_true, y_pred, average='weighted')
        self.assertGreater(recall, 0.0)
        self.assertLessEqual(recall, 1.0)


class TestComputeF1Score(unittest.TestCase):
    """Test F1 score computation."""
    
    def test_perfect_f1(self):
        """Test F1 with perfect predictions."""
        y_true = [0, 1, 2, 0, 1, 2]
        y_pred = [0, 1, 2, 0, 1, 2]
        f1 = compute_f1_score(y_true, y_pred, average='macro')
        self.assertEqual(f1, 1.0)
    
    def test_binary_f1(self):
        """Test F1 for binary classification."""
        y_true = [0, 0, 1, 1]
        y_pred = [0, 1, 1, 1]
        f1 = compute_f1_score(y_true, y_pred, average='binary')
        # Precision = 2/3, Recall = 1, F1 = 2 * (2/3 * 1) / (2/3 + 1) = 4/5
        self.assertAlmostEqual(f1, 0.8, places=5)
    
    def test_f1_is_harmonic_mean(self):
        """Test that F1 with micro averaging is harmonic mean of precision and recall."""
        y_true = [0, 0, 1, 1, 2, 2]
        y_pred = [0, 0, 0, 1, 2, 2]
        
        # With micro averaging, F1 is exactly the harmonic mean of precision and recall
        precision = compute_precision(y_true, y_pred, average='micro')
        recall = compute_recall(y_true, y_pred, average='micro')
        f1 = compute_f1_score(y_true, y_pred, average='micro')
        
        expected_f1 = 2 * (precision * recall) / (precision + recall)
        self.assertAlmostEqual(f1, expected_f1, places=5)


class TestComputeConfusionMatrix(unittest.TestCase):
    """Test confusion matrix computation."""
    
    def test_perfect_predictions(self):
        """Test confusion matrix with perfect predictions."""
        y_true = [0, 1, 2]
        y_pred = [0, 1, 2]
        cm = compute_confusion_matrix(y_true, y_pred)
        expected = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        np.testing.assert_array_equal(cm, expected)
    
    def test_binary_confusion_matrix(self):
        """Test binary confusion matrix."""
        y_true = [0, 0, 1, 1]
        y_pred = [0, 1, 1, 1]
        cm = compute_confusion_matrix(y_true, y_pred)
        # TN=1, FP=1, FN=0, TP=2
        expected = np.array([[1, 1], [0, 2]])
        np.testing.assert_array_equal(cm, expected)
    
    def test_multiclass_confusion_matrix(self):
        """Test multi-class confusion matrix."""
        y_true = [0, 1, 2, 0, 1, 2]
        y_pred = [0, 2, 1, 0, 1, 2]
        cm = compute_confusion_matrix(y_true, y_pred)
        expected = np.array([[2, 0, 0], [0, 1, 1], [0, 1, 1]])
        np.testing.assert_array_equal(cm, expected)
    
    def test_normalized_confusion_matrix(self):
        """Test normalized confusion matrix."""
        y_true = [0, 0, 1, 1]
        y_pred = [0, 1, 1, 1]
        cm = compute_confusion_matrix(y_true, y_pred, normalize='true')
        # Row sums should be 1
        row_sums = cm.sum(axis=1)
        np.testing.assert_array_almost_equal(row_sums, [1.0, 1.0])
    
    def test_confusion_matrix_with_labels(self):
        """Test confusion matrix with specific label ordering."""
        y_true = [0, 2, 1]
        y_pred = [0, 2, 1]
        cm = compute_confusion_matrix(y_true, y_pred, labels=[2, 1, 0])
        # Labels ordered as [2, 1, 0]
        expected = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        np.testing.assert_array_equal(cm, expected)


class TestComputeAllMetrics(unittest.TestCase):
    """Test computation of all metrics together."""
    
    def test_all_metrics_structure(self):
        """Test that all metrics are computed and returned."""
        y_true = [0, 1, 2, 0, 1, 2]
        y_pred = [0, 1, 2, 0, 1, 2]
        metrics = compute_all_metrics(y_true, y_pred)
        
        # Check all required keys are present
        required_keys = ['accuracy', 'precision', 'recall', 'f1_score', 
                        'confusion_matrix', 'classification_report']
        for key in required_keys:
            self.assertIn(key, metrics)
    
    def test_all_metrics_values(self):
        """Test that all metric values are correct."""
        y_true = [0, 1, 2, 0, 1, 2]
        y_pred = [0, 1, 2, 0, 1, 2]
        metrics = compute_all_metrics(y_true, y_pred, average='macro')
        
        # Perfect predictions should give all 1.0
        self.assertEqual(metrics['accuracy'], 1.0)
        self.assertEqual(metrics['precision'], 1.0)
        self.assertEqual(metrics['recall'], 1.0)
        self.assertEqual(metrics['f1_score'], 1.0)
    
    def test_all_metrics_with_target_names(self):
        """Test metrics with target names for classification report."""
        y_true = [0, 1, 2, 0, 1, 2]
        y_pred = [0, 1, 2, 0, 1, 2]
        target_names = ['Class A', 'Class B', 'Class C']
        metrics = compute_all_metrics(y_true, y_pred, target_names=target_names)
        
        # Check that target names appear in classification report
        self.assertIn('Class A', metrics['classification_report'])
        self.assertIn('Class B', metrics['classification_report'])
        self.assertIn('Class C', metrics['classification_report'])


class TestComputePerClassMetrics(unittest.TestCase):
    """Test per-class metrics computation."""
    
    def test_per_class_metrics_structure(self):
        """Test that per-class metrics have correct structure."""
        y_true = [0, 1, 2, 0, 1, 2]
        y_pred = [0, 1, 2, 0, 1, 2]
        per_class = compute_per_class_metrics(y_true, y_pred)
        
        # Should have 3 classes
        self.assertEqual(len(per_class), 3)
        
        # Each class should have precision, recall, f1_score
        for class_metrics in per_class.values():
            self.assertIn('precision', class_metrics)
            self.assertIn('recall', class_metrics)
            self.assertIn('f1_score', class_metrics)
            self.assertIn('label', class_metrics)
    
    def test_per_class_metrics_with_names(self):
        """Test per-class metrics with custom class names."""
        y_true = [0, 1, 2, 0, 1, 2]
        y_pred = [0, 1, 2, 0, 1, 2]
        target_names = ['Alice', 'Bob', 'Charlie']
        per_class = compute_per_class_metrics(y_true, y_pred, target_names=target_names)
        
        # Check class names
        self.assertIn('Alice', per_class)
        self.assertIn('Bob', per_class)
        self.assertIn('Charlie', per_class)
    
    def test_per_class_metrics_values(self):
        """Test per-class metric values."""
        y_true = [0, 0, 1, 1]
        y_pred = [0, 1, 1, 1]
        per_class = compute_per_class_metrics(y_true, y_pred)
        
        # Class 0: TP=1, FP=0, FN=1 -> Precision=1.0, Recall=0.5
        self.assertEqual(per_class['0']['precision'], 1.0)
        self.assertEqual(per_class['0']['recall'], 0.5)
        
        # Class 1: TP=2, FP=1, FN=0 -> Precision=0.667, Recall=1.0
        self.assertAlmostEqual(per_class['1']['precision'], 2/3, places=5)
        self.assertEqual(per_class['1']['recall'], 1.0)


class TestPrintMetricsReport(unittest.TestCase):
    """Test metrics report printing."""
    
    def test_print_metrics_report(self):
        """Test that metrics report prints without errors."""
        y_true = [0, 1, 2, 0, 1, 2]
        y_pred = [0, 1, 2, 0, 1, 2]
        metrics = compute_all_metrics(y_true, y_pred)
        
        # Should not raise any exceptions
        try:
            print_metrics_report(metrics, title="Test Report")
        except Exception as e:
            self.fail(f"print_metrics_report raised an exception: {e}")


class TestEdgeCases(unittest.TestCase):
    """Test edge cases and error handling."""
    
    def test_single_class(self):
        """Test metrics with only one class."""
        y_true = [0, 0, 0, 0]
        y_pred = [0, 0, 0, 0]
        
        accuracy = compute_accuracy(y_true, y_pred)
        self.assertEqual(accuracy, 1.0)
        
        # Precision/recall/F1 should handle single class
        precision = compute_precision(y_true, y_pred, average='macro', zero_division=0)
        recall = compute_recall(y_true, y_pred, average='macro', zero_division=0)
        f1 = compute_f1_score(y_true, y_pred, average='macro', zero_division=0)
        
        self.assertIsInstance(precision, float)
        self.assertIsInstance(recall, float)
        self.assertIsInstance(f1, float)
    
    def test_empty_predictions(self):
        """Test behavior with empty predictions."""
        y_true = []
        y_pred = []
        
        # Should handle empty arrays without crashing
        try:
            accuracy = compute_accuracy(y_true, y_pred)
        except ValueError:
            # sklearn may raise ValueError for empty arrays
            pass
    
    def test_mismatched_lengths(self):
        """Test error handling for mismatched array lengths."""
        y_true = [0, 1, 2]
        y_pred = [0, 1]
        
        # Should raise ValueError
        with self.assertRaises(ValueError):
            compute_accuracy(y_true, y_pred)


if __name__ == '__main__':
    unittest.main()
