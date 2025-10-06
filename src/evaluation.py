"""
Evaluation utilities for text classification models.

This module provides comprehensive evaluation metrics and visualization tools
for assessing model performance on various classification tasks.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns


class ClassificationEvaluator:
    """
    Comprehensive evaluation class for text classification models.
    """
    
    def __init__(self, class_names: Optional[List[str]] = None):
        """
        Initialize the evaluator.
        
        Args:
            class_names (Optional[List[str]]): Names of the classes for reporting.
        """
        self.class_names = class_names
    
    def evaluate_binary_classification(self, y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
        """
        Evaluate binary classification performance.
        
        Args:
            y_true (List[int]): Ground truth labels.
            y_pred (List[int]): Predicted labels.
            
        Returns:
            Dict[str, float]: Comprehensive evaluation metrics.
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred) * 100,
            'precision': precision_score(y_true, y_pred, average='binary') * 100,
            'recall': recall_score(y_true, y_pred, average='binary') * 100,
            'f1_score': f1_score(y_true, y_pred, average='binary') * 100,
            'f1_score_macro': f1_score(y_true, y_pred, average='macro') * 100,
            'f1_score_weighted': f1_score(y_true, y_pred, average='weighted') * 100
        }
        
        return metrics
    
    def evaluate_multiclass_classification(self, y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
        """
        Evaluate multiclass classification performance.
        
        Args:
            y_true (List[int]): Ground truth labels.
            y_pred (List[int]): Predicted labels.
            
        Returns:
            Dict[str, float]: Comprehensive evaluation metrics.
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred) * 100,
            'precision_macro': precision_score(y_true, y_pred, average='macro') * 100,
            'precision_weighted': precision_score(y_true, y_pred, average='weighted') * 100,
            'recall_macro': recall_score(y_true, y_pred, average='macro') * 100,
            'recall_weighted': recall_score(y_true, y_pred, average='weighted') * 100,
            'f1_score_macro': f1_score(y_true, y_pred, average='macro') * 100,
            'f1_score_weighted': f1_score(y_true, y_pred, average='weighted') * 100
        }
        
        return metrics
    
    def evaluate_multilabel_classification(self, y_true: np.ndarray, y_pred: np.ndarray,
                                         class_names: Optional[List[str]] = None) -> Dict[str, float]:
        """
        Evaluate multilabel classification performance.
        
        Args:
            y_true (np.ndarray): Ground truth labels (binary matrix).
            y_pred (np.ndarray): Predicted labels (binary matrix).
            class_names (Optional[List[str]]): Names of the classes.
            
        Returns:
            Dict[str, float]: Comprehensive evaluation metrics.
        """
        # Overall metrics
        exact_match = np.all(y_true == y_pred, axis=1)
        overall_accuracy = np.mean(exact_match) * 100
        
        # Per-class metrics
        per_class_metrics = {}
        n_classes = y_true.shape[1]
        
        for i in range(n_classes):
            class_name = class_names[i] if class_names else f"Class_{i}"
            
            true_class = y_true[:, i]
            pred_class = y_pred[:, i]
            
            # Skip if class is not present in ground truth
            if np.sum(true_class) == 0:
                continue
            
            per_class_metrics[class_name] = {
                'precision': precision_score(true_class, pred_class, zero_division=0) * 100,
                'recall': recall_score(true_class, pred_class, zero_division=0) * 100,
                'f1_score': f1_score(true_class, pred_class, zero_division=0) * 100,
                'support': int(np.sum(true_class))
            }
        
        # Macro-averaged metrics
        metrics = {
            'overall_accuracy': overall_accuracy,
            'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0) * 100,
            'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0) * 100,
            'f1_score_macro': f1_score(y_true, y_pred, average='macro', zero_division=0) * 100,
            'precision_micro': precision_score(y_true, y_pred, average='micro', zero_division=0) * 100,
            'recall_micro': recall_score(y_true, y_pred, average='micro', zero_division=0) * 100,
            'f1_score_micro': f1_score(y_true, y_pred, average='micro', zero_division=0) * 100,
            'per_class_metrics': per_class_metrics
        }
        
        return metrics
    
    def plot_confusion_matrix(self, y_true: List[int], y_pred: List[int], 
                            title: str = "Confusion Matrix", save_path: Optional[str] = None):
        """
        Plot confusion matrix for classification results.
        
        Args:
            y_true (List[int]): Ground truth labels.
            y_pred (List[int]): Predicted labels.
            title (str): Title for the plot.
            save_path (Optional[str]): Path to save the plot.
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.class_names, yticklabels=self.class_names)
        plt.title(title)
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_performance_metrics(self, metrics: Dict[str, float], 
                               title: str = "Model Performance Metrics", 
                               save_path: Optional[str] = None):
        """
        Plot performance metrics as a bar chart.
        
        Args:
            metrics (Dict[str, float]): Dictionary of metric names and values.
            title (str): Title for the plot.
            save_path (Optional[str]): Path to save the plot.
        """
        # Filter out non-numeric metrics
        plot_metrics = {k: v for k, v in metrics.items() 
                       if isinstance(v, (int, float)) and k != 'per_class_metrics'}
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(range(len(plot_metrics)), list(plot_metrics.values()))
        plt.xticks(range(len(plot_metrics)), list(plot_metrics.keys()), rotation=45)
        plt.title(title)
        plt.ylabel('Score (%)')
        plt.ylim(0, 100)
        
        # Add value labels on bars
        for bar, value in zip(bars, plot_metrics.values()):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                    f'{value:.1f}%', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def print_detailed_report(self, y_true: List[int], y_pred: List[int], 
                            target_names: Optional[List[str]] = None):
        """
        Print detailed classification report.
        
        Args:
            y_true (List[int]): Ground truth labels.
            y_pred (List[int]): Predicted labels.
            target_names (Optional[List[str]]): Names of the target classes.
        """
        print("Detailed Classification Report:")
        print("=" * 50)
        print(classification_report(y_true, y_pred, target_names=target_names))
    
    def print_summary_metrics(self, metrics: Dict[str, float]):
        """
        Print a summary of key metrics.
        
        Args:
            metrics (Dict[str, float]): Dictionary of metrics to display.
        """
        print("Model Performance Summary:")
        print("=" * 30)
        
        for metric_name, value in metrics.items():
            if isinstance(value, (int, float)):
                print(f"{metric_name.replace('_', ' ').title()}: {value:.2f}%")
        
        # Print per-class metrics if available
        if 'per_class_metrics' in metrics:
            print("\nPer-Class Performance:")
            print("-" * 20)
            for class_name, class_metrics in metrics['per_class_metrics'].items():
                print(f"\n{class_name}:")
                for metric, value in class_metrics.items():
                    if isinstance(value, (int, float)):
                        print(f"  {metric.replace('_', ' ').title()}: {value:.2f}%")
                    else:
                        print(f"  {metric.replace('_', ' ').title()}: {value}")
