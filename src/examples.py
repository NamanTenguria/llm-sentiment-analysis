"""
Example usage scripts for the BERT-based text classification system.

This module demonstrates how to use the BERT classifier for various tasks
including sentiment analysis, toxicity detection, and multilabel classification.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.bert_classifier import BERTClassifier, MultiLabelBERTClassifier
from src.data_loader import DatasetLoader
from src.evaluation import ClassificationEvaluator


def example_binary_sentiment_analysis():
    """
    Example: Binary sentiment analysis using BERT.
    """
    print("=" * 60)
    print("EXAMPLE 1: Binary Sentiment Analysis")
    print("=" * 60)
    
    # Initialize classifier
    classifier = BERTClassifier(num_labels=2)
    
    # Sample texts for sentiment analysis
    sample_texts = [
        "I love sunny days!",
        "I really hate getting sick.",
        "This movie is absolutely fantastic!",
        "The weather is terrible today.",
        "I'm so excited about the vacation!",
        "This food tastes horrible.",
        "What a beautiful sunset!",
        "I can't stand this noise."
    ]
    
    # Predict sentiments
    results = classifier.predict_binary_sentiment(sample_texts)
    
    # Display results
    print("Sentiment Analysis Results:")
    print("-" * 40)
    for result in results:
        print(f"Text: '{result['text']}'")
        print(f"Predicted: {result['predicted_label']} (Confidence: {result['confidence']:.2f})")
        print(f"Probabilities: {result['class_probabilities']}")
        print("-" * 40)


def example_toxicity_detection():
    """
    Example: Toxicity detection using the toxic-chat dataset.
    """
    print("=" * 60)
    print("EXAMPLE 2: Toxicity Detection")
    print("=" * 60)
    
    # Load toxic-chat dataset
    print("Loading toxic-chat dataset...")
    texts, true_labels = DatasetLoader.load_toxic_chat_dataset(samples_per_class=25)
    
    # Initialize classifier
    classifier = BERTClassifier(num_labels=2)
    
    # Evaluate on dataset
    print("Evaluating toxicity detection...")
    metrics = classifier.evaluate_binary_classification(texts, true_labels)
    
    # Display results
    evaluator = ClassificationEvaluator(['Non-Toxic', 'Toxic'])
    evaluator.print_summary_metrics(metrics)
    
    # Show some example predictions
    print("\nSample Predictions:")
    print("-" * 40)
    results = classifier.predict_toxicity(texts[:5])
    for result in results:
        print(f"Text: '{result['text'][:100]}...'")
        print(f"Predicted: {result['predicted_label']} (Confidence: {result['confidence']:.2f})")
        print("-" * 40)


def example_multilabel_classification():
    """
    Example: Multilabel classification using URL classification dataset.
    """
    print("=" * 60)
    print("EXAMPLE 3: Multilabel Classification")
    print("=" * 60)
    
    # Load URL classification dataset
    print("Loading URL classification dataset...")
    texts, true_labels, label2id = DatasetLoader.load_url_classification_dataset(
        samples_per_class=15, top_n_classes=5
    )
    
    # Create id2label mapping
    id2label = {i: label for label, i in label2id.items()}
    
    # Initialize multilabel classifier
    classifier = MultiLabelBERTClassifier(
        label2id=label2id,
        id2label=id2label
    )
    
    # Evaluate on dataset
    print("Evaluating multilabel classification...")
    metrics = classifier.evaluate_multilabel(texts, true_labels, threshold=0.4)
    
    # Display results
    evaluator = ClassificationEvaluator(list(label2id.keys()))
    evaluator.print_summary_metrics(metrics)
    
    # Show some example predictions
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


def example_custom_evaluation():
    """
    Example: Custom evaluation with detailed metrics and visualizations.
    """
    print("=" * 60)
    print("EXAMPLE 4: Custom Evaluation")
    print("=" * 60)
    
    # Create sample data
    texts, true_labels = DatasetLoader.create_sample_sentiment_data()
    
    # Initialize classifier and evaluator
    classifier = BERTClassifier(num_labels=2)
    evaluator = ClassificationEvaluator(['Negative', 'Positive'])
    
    # Get predictions
    predicted_classes, _ = classifier.predict(texts)
    
    # Evaluate
    metrics = evaluator.evaluate_binary_classification(true_labels, predicted_classes.tolist())
    
    # Print detailed report
    evaluator.print_detailed_report(true_labels, predicted_classes.tolist(), 
                                  target_names=['Negative', 'Positive'])
    
    # Print summary
    evaluator.print_summary_metrics(metrics)
    
    # Show individual predictions
    print("\nIndividual Predictions:")
    print("-" * 40)
    results = classifier.predict_binary_sentiment(texts)
    
    for i, result in enumerate(results):
        actual_label = 'Positive' if true_labels[i] == 1 else 'Negative'
        correct = "✓" if result['predicted_label'] == actual_label else "✗"
        print(f"{correct} '{result['text']}'")
        print(f"   Predicted: {result['predicted_label']} | Actual: {actual_label}")
        print(f"   Confidence: {result['confidence']:.2f}")


def main():
    """
    Run all examples.
    """
    print("BERT Text Classification Examples")
    print("=" * 60)
    print("This script demonstrates various uses of the BERT classifier.")
    print("Note: First run may take longer due to model downloading.")
    print("=" * 60)
    
    try:
        # Run examples
        example_binary_sentiment_analysis()
        print("\n")
        
        example_toxicity_detection()
        print("\n")
        
        example_multilabel_classification()
        print("\n")
        
        example_custom_evaluation()
        
        print("\n" + "=" * 60)
        print("All examples completed successfully!")
        print("=" * 60)
        
    except Exception as e:
        print(f"Error running examples: {e}")
        print("Please check your internet connection and try again.")


if __name__ == "__main__":
    main()
