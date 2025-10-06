#!/usr/bin/env python3
"""
Main entry point for the LLM Sentiment Analysis project.

This script provides a command-line interface for running various classification tasks.
"""

import argparse
import sys
import os
from typing import List

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.bert_classifier import BERTClassifier, MultiLabelBERTClassifier
from src.data_loader import DatasetLoader
from src.evaluation import ClassificationEvaluator


def run_sentiment_analysis(texts: List[str], verbose: bool = True):
    """
    Run binary sentiment analysis on provided texts.
    
    Args:
        texts (List[str]): List of texts to analyze.
        verbose (bool): Whether to print detailed results.
    """
    print("Running Binary Sentiment Analysis...")
    print("=" * 50)
    
    classifier = BERTClassifier(num_labels=2)
    results = classifier.predict_binary_sentiment(texts)
    
    if verbose:
        for result in results:
            print(f"Text: '{result['text']}'")
            print(f"Predicted: {result['predicted_label']} (Confidence: {result['confidence']:.2f})")
            print(f"Probabilities: {result['class_probabilities']}")
            print("-" * 40)
    
    return results


def run_toxicity_detection(samples_per_class: int = 50, verbose: bool = True):
    """
    Run toxicity detection evaluation on toxic-chat dataset.
    
    Args:
        samples_per_class (int): Number of samples per class to use.
        verbose (bool): Whether to print detailed results.
    """
    print("Running Toxicity Detection Evaluation...")
    print("=" * 50)
    
    # Load dataset
    texts, true_labels = DatasetLoader.load_toxic_chat_dataset(samples_per_class=samples_per_class)
    
    # Initialize classifier and evaluator
    classifier = BERTClassifier(num_labels=2)
    evaluator = ClassificationEvaluator(['Non-Toxic', 'Toxic'])
    
    # Evaluate
    metrics = classifier.evaluate_binary_classification(texts, true_labels)
    
    if verbose:
        evaluator.print_summary_metrics(metrics)
        
        # Show sample predictions
        print("\nSample Predictions:")
        print("-" * 40)
        results = classifier.predict_toxicity(texts[:5])
        for result in results:
            text_preview = result['text'][:100] + "..." if len(result['text']) > 100 else result['text']
            print(f"Text: '{text_preview}'")
            print(f"Predicted: {result['predicted_label']} (Confidence: {result['confidence']:.2f})")
            print("-" * 40)
    
    return metrics


def run_multilabel_classification(samples_per_class: int = 20, top_n_classes: int = 5, verbose: bool = True):
    """
    Run multilabel classification evaluation on URL classification dataset.
    
    Args:
        samples_per_class (int): Number of samples per class to use.
        top_n_classes (int): Number of top classes to select.
        verbose (bool): Whether to print detailed results.
    """
    print("Running Multilabel Classification Evaluation...")
    print("=" * 50)
    
    # Load dataset
    texts, true_labels, label2id = DatasetLoader.load_url_classification_dataset(
        samples_per_class=samples_per_class, 
        top_n_classes=top_n_classes
    )
    
    # Create label mappings
    id2label = {i: label for label, i in label2id.items()}
    
    # Initialize classifier and evaluator
    classifier = MultiLabelBERTClassifier(label2id=label2id, id2label=id2label)
    evaluator = ClassificationEvaluator(list(label2id.keys()))
    
    # Evaluate
    metrics = classifier.evaluate_multilabel(texts, true_labels, threshold=0.4)
    
    if verbose:
        evaluator.print_summary_metrics(metrics)
        
        # Show sample predictions
        print("\nSample Predictions:")
        print("-" * 40)
        predicted_labels, probabilities = classifier.predict_multilabel(texts[:3], threshold=0.4)
        
        for i, text in enumerate(texts[:3]):
            print(f"URL: '{text}'")
            print("Predicted labels:")
            for j, (label, prob) in enumerate(zip(id2label.values(), probabilities[i])):
                if predicted_labels[i][j] == 1:
                    print(f"  - {label}: {prob:.2f}")
            print("True labels:", true_labels[i])
            print("-" * 40)
    
    return metrics


def run_examples():
    """Run all examples from the examples module."""
    print("Running All Examples...")
    print("=" * 50)
    
    from src.examples import main as examples_main
    examples_main()


def main():
    """Main entry point with command-line argument parsing."""
    parser = argparse.ArgumentParser(
        description="LLM Sentiment Analysis - BERT-based text classification toolkit",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s sentiment "I love this movie!" "This is terrible."
  %(prog)s toxicity --samples 100
  %(prog)s multilabel --samples 50 --top-classes 3
  %(prog)s examples
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Sentiment analysis command
    sentiment_parser = subparsers.add_parser('sentiment', help='Run binary sentiment analysis')
    sentiment_parser.add_argument('texts', nargs='+', help='Texts to analyze')
    sentiment_parser.add_argument('--verbose', action='store_true', default=True, help='Print detailed results')
    
    # Toxicity detection command
    toxicity_parser = subparsers.add_parser('toxicity', help='Run toxicity detection evaluation')
    toxicity_parser.add_argument('--samples', type=int, default=50, help='Samples per class (default: 50)')
    toxicity_parser.add_argument('--verbose', action='store_true', default=True, help='Print detailed results')
    
    # Multilabel classification command
    multilabel_parser = subparsers.add_parser('multilabel', help='Run multilabel classification evaluation')
    multilabel_parser.add_argument('--samples', type=int, default=20, help='Samples per class (default: 20)')
    multilabel_parser.add_argument('--top-classes', type=int, default=5, help='Number of top classes (default: 5)')
    multilabel_parser.add_argument('--verbose', action='store_true', default=True, help='Print detailed results')
    
    # Examples command
    subparsers.add_parser('examples', help='Run all examples')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    try:
        if args.command == 'sentiment':
            run_sentiment_analysis(args.texts, args.verbose)
        elif args.command == 'toxicity':
            run_toxicity_detection(args.samples, args.verbose)
        elif args.command == 'multilabel':
            run_multilabel_classification(args.samples, args.top_classes, args.verbose)
        elif args.command == 'examples':
            run_examples()
        
        print("\n" + "=" * 50)
        print("Task completed successfully!")
        print("=" * 50)
        
    except Exception as e:
        print(f"Error: {e}")
        print("Please check your internet connection and try again.")
        sys.exit(1)


if __name__ == "__main__":
    main()
