"""
Data loading and preprocessing utilities for various datasets.

This module provides functions to load and preprocess datasets from Hugging Face
for different classification tasks including sentiment analysis, toxicity detection,
and multilabel classification.
"""

from typing import List, Dict, Tuple, Optional
from datasets import load_dataset, Dataset, concatenate_datasets
from collections import Counter
import numpy as np


class DatasetLoader:
    """
    Utility class for loading and preprocessing datasets for classification tasks.
    """
    
    @staticmethod
    def load_toxic_chat_dataset(config: str = "toxicchat0124", 
                               samples_per_class: int = 50) -> Tuple[List[str], List[int]]:
        """
        Load and preprocess the toxic-chat dataset from Hugging Face.
        
        Args:
            config (str): Dataset configuration to use.
            samples_per_class (int): Number of samples to select per class.
            
        Returns:
            Tuple[List[str], List[int]]: Texts and corresponding toxicity labels.
        """
        print(f"Loading toxic-chat dataset with config: {config}")
        
        # Load the dataset
        dataset = load_dataset("lmsys/toxic-chat", config)
        
        # Filter and select samples
        toxic_examples = dataset['train'].filter(
            lambda x: x['toxicity'] == 1
        ).shuffle(seed=42).select(range(samples_per_class))
        
        non_toxic_examples = dataset['train'].filter(
            lambda x: x['toxicity'] == 0
        ).shuffle(seed=42).select(range(samples_per_class))
        
        # Combine datasets
        test_data = concatenate_datasets([toxic_examples, non_toxic_examples])
        
        # Extract texts and labels
        texts = test_data['user_input']
        labels = test_data['toxicity']
        
        print(f"Loaded {len(texts)} examples ({samples_per_class} toxic, {samples_per_class} non-toxic)")
        
        return texts, labels
    
    @staticmethod
    def load_url_classification_dataset(samples_per_class: int = 20, 
                                      top_n_classes: int = 5) -> Tuple[List[str], List[List[str]], Dict[str, int]]:
        """
        Load and preprocess the URL classification dataset from Hugging Face.
        
        Args:
            samples_per_class (int): Number of samples to select per class.
            top_n_classes (int): Number of top classes to select.
            
        Returns:
            Tuple[List[str], List[List[str]], Dict[str, int]]: 
                URLs, multilabel classifications, and label2id mapping.
        """
        print(f"Loading URL classification dataset...")
        
        # Load the dataset
        dataset = load_dataset("snats/url-classifications")
        
        # Extract all labels and find top classes
        label_lists = dataset['train']['classification']
        all_labels = [label for sublist in label_lists for label in sublist]
        label_counts = Counter(all_labels)
        top_classes = [label for label, _ in label_counts.most_common(top_n_classes)]
        
        print(f"Top {top_n_classes} classes: {top_classes}")
        
        # Filter dataset to include only examples with top classes
        filtered_dataset = dataset['train'].filter(
            lambda x: any(label in top_classes for label in x['classification'])
        )
        
        # Select samples for each class
        selected_indices = []
        label_example_counts = {label: 0 for label in top_classes}
        selected_ids = set()
        
        for idx, example in enumerate(filtered_dataset):
            labels = example['classification']
            example_id = idx
            
            if example_id in selected_ids:
                continue
                
            common_labels = set(labels).intersection(top_classes)
            for label in common_labels:
                if label_example_counts[label] < samples_per_class:
                    selected_indices.append(idx)
                    selected_ids.add(example_id)
                    label_example_counts[label] += 1
                    break
                    
            if all(count >= samples_per_class for count in label_example_counts.values()):
                break
        
        print(f"Label example counts: {label_example_counts}")
        print(f"Total selected examples: {len(selected_indices)}")
        
        # Create final dataset
        selected_dataset = filtered_dataset.select(selected_indices)
        
        # Extract data
        texts = selected_dataset['url']
        labels = selected_dataset['classification']
        
        # Create label mappings
        label2id = {label: i for i, label in enumerate(top_classes)}
        
        return texts, labels, label2id
    
    @staticmethod
    def create_sample_sentiment_data() -> Tuple[List[str], List[int]]:
        """
        Create sample sentiment data for testing purposes.
        
        Returns:
            Tuple[List[str], List[int]]: Sample texts and sentiment labels.
        """
        texts = [
            "I love sunny days!",
            "I really hate getting sick.",
            "This movie is absolutely fantastic!",
            "The weather is terrible today.",
            "I'm so excited about the vacation!",
            "This food tastes horrible.",
            "What a beautiful sunset!",
            "I can't stand this noise.",
            "The concert was amazing!",
            "This is the worst day ever."
        ]
        
        labels = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]  # 1 = positive, 0 = negative
        
        return texts, labels
    
    @staticmethod
    def balance_dataset(texts: List[str], labels: List[int], 
                       samples_per_class: int = 100) -> Tuple[List[str], List[int]]:
        """
        Balance a dataset by selecting equal samples from each class.
        
        Args:
            texts (List[str]): Input texts.
            labels (List[int]): Corresponding labels.
            samples_per_class (int): Maximum samples per class.
            
        Returns:
            Tuple[List[str], List[int]]: Balanced texts and labels.
        """
        from collections import defaultdict
        import random
        
        # Group by class
        class_samples = defaultdict(list)
        for text, label in zip(texts, labels):
            class_samples[label].append((text, label))
        
        # Sample from each class
        balanced_texts = []
        balanced_labels = []
        
        for class_label, samples in class_samples.items():
            if len(samples) > samples_per_class:
                samples = random.sample(samples, samples_per_class)
            
            for text, label in samples:
                balanced_texts.append(text)
                balanced_labels.append(label)
        
        return balanced_texts, balanced_labels
