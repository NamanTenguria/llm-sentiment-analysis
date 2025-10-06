"""
BERT-based text classification module for various NLP tasks.

This module provides a unified interface for using BERT models for different
classification tasks including sentiment analysis, toxicity detection, and
multilabel classification.
"""

import torch
import numpy as np
from typing import List, Dict, Tuple, Optional, Union
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.metrics import accuracy_score, f1_score
from collections import Counter


class BERTClassifier:
    """
    A flexible BERT-based classifier for various text classification tasks.
    
    This class provides methods for binary classification, multilabel classification,
    and evaluation metrics computation.
    """
    
    def __init__(self, model_name: str = "bert-base-uncased", num_labels: int = 2):
        """
        Initialize the BERT classifier.
        
        Args:
            model_name (str): Name of the BERT model to use. Default is "bert-base-uncased".
            num_labels (int): Number of classification labels. Default is 2 for binary classification.
        """
        self.model_name = model_name
        self.num_labels = num_labels
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize tokenizer and model
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertForSequenceClassification.from_pretrained(
            model_name, 
            num_labels=num_labels
        )
        self.model.to(self.device)
        self.model.eval()
        
    def tokenize_texts(self, texts: List[str], max_length: int = 512) -> Dict[str, torch.Tensor]:
        """
        Tokenize a list of texts for BERT input.
        
        Args:
            texts (List[str]): List of input texts to tokenize.
            max_length (int): Maximum sequence length for truncation.
            
        Returns:
            Dict[str, torch.Tensor]: Tokenized inputs ready for BERT model.
        """
        inputs = self.tokenizer(
            texts, 
            padding=True, 
            truncation=True, 
            max_length=max_length,
            return_tensors="pt"
        )
        
        # Move inputs to the same device as the model
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        return inputs
    
    def predict(self, texts: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict labels for a list of texts.
        
        Args:
            texts (List[str]): List of input texts to classify.
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: Predicted classes and confidence scores.
        """
        inputs = self.tokenize_texts(texts)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits.cpu().numpy()
            
        predicted_classes = np.argmax(logits, axis=-1)
        confidence_scores = torch.softmax(torch.tensor(logits), dim=-1).numpy()
        
        return predicted_classes, confidence_scores
    
    def predict_binary_sentiment(self, texts: List[str]) -> List[Dict[str, Union[str, float]]]:
        """
        Predict binary sentiment (positive/negative) for texts.
        
        Args:
            texts (List[str]): List of input texts to analyze.
            
        Returns:
            List[Dict[str, Union[str, float]]]: List of predictions with labels and confidence scores.
        """
        predicted_classes, confidence_scores = self.predict(texts)
        label_map = {0: 'Negative', 1: 'Positive'}
        
        results = []
        for i, (pred_class, conf_scores) in enumerate(zip(predicted_classes, confidence_scores)):
            results.append({
                'text': texts[i],
                'predicted_label': label_map[pred_class],
                'confidence': float(conf_scores[pred_class]),
                'class_probabilities': {
                    label_map[j]: float(score) for j, score in enumerate(conf_scores)
                }
            })
        
        return results
    
    def predict_toxicity(self, texts: List[str]) -> List[Dict[str, Union[str, float]]]:
        """
        Predict toxicity (toxic/non-toxic) for texts.
        
        Args:
            texts (List[str]): List of input texts to analyze.
            
        Returns:
            List[Dict[str, Union[str, float]]]: List of predictions with labels and confidence scores.
        """
        predicted_classes, confidence_scores = self.predict(texts)
        label_map = {0: 'Non-Toxic', 1: 'Toxic'}
        
        results = []
        for i, (pred_class, conf_scores) in enumerate(zip(predicted_classes, confidence_scores)):
            results.append({
                'text': texts[i],
                'predicted_label': label_map[pred_class],
                'confidence': float(conf_scores[pred_class]),
                'class_probabilities': {
                    label_map[j]: float(score) for j, score in enumerate(conf_scores)
                }
            })
        
        return results
    
    def evaluate_binary_classification(self, texts: List[str], true_labels: List[int]) -> Dict[str, float]:
        """
        Evaluate binary classification performance.
        
        Args:
            texts (List[str]): List of input texts.
            true_labels (List[int]): Ground truth labels (0 or 1).
            
        Returns:
            Dict[str, float]: Evaluation metrics including accuracy and F1 score.
        """
        predicted_classes, _ = self.predict(texts)
        
        accuracy = accuracy_score(true_labels, predicted_classes) * 100
        f1 = f1_score(true_labels, predicted_classes, average='binary') * 100
        
        return {
            'accuracy': accuracy,
            'f1_score': f1,
            'predictions': predicted_classes.tolist(),
            'true_labels': true_labels
        }


class MultiLabelBERTClassifier(BERTClassifier):
    """
    BERT classifier specifically designed for multilabel classification tasks.
    """
    
    def __init__(self, model_name: str = "bert-base-uncased", 
                 label2id: Dict[str, int] = None,
                 id2label: Dict[int, str] = None):
        """
        Initialize multilabel BERT classifier.
        
        Args:
            model_name (str): Name of the BERT model to use.
            label2id (Dict[str, int]): Mapping from label names to IDs.
            id2label (Dict[int, str]): Mapping from IDs to label names.
        """
        self.label2id = label2id or {}
        self.id2label = id2label or {i: f"label_{i}" for i in range(len(self.label2id))}
        num_labels = len(self.label2id)
        
        super().__init__(model_name, num_labels)
        
        # Reinitialize model with proper multilabel configuration
        self.model = BertForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            id2label=self.id2label,
            label2id=self.label2id,
            problem_type="multi_label_classification"
        )
        self.model.to(self.device)
        self.model.eval()
    
    def encode_multilabel_targets(self, labels: List[List[str]]) -> np.ndarray:
        """
        Encode multilabel targets into binary matrix format.
        
        Args:
            labels (List[List[str]]): List of label sets for each sample.
            
        Returns:
            np.ndarray: Binary matrix of shape (n_samples, n_labels).
        """
        encoding = np.zeros((len(labels), len(self.label2id)))
        for i, label_set in enumerate(labels):
            for label in label_set:
                if label in self.label2id:
                    encoding[i, self.label2id[label]] = 1
        return encoding
    
    def predict_multilabel(self, texts: List[str], threshold: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict multilabel classifications for texts.
        
        Args:
            texts (List[str]): List of input texts to classify.
            threshold (float): Threshold for binary classification from probabilities.
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: Predicted binary labels and probabilities.
        """
        inputs = self.tokenize_texts(texts)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits.cpu().numpy()
            
        # Apply sigmoid activation for multilabel classification
        probabilities = 1 / (1 + np.exp(-logits))  # Sigmoid activation
        predicted_labels = (probabilities >= threshold).astype(int)
        
        return predicted_labels, probabilities
    
    def evaluate_multilabel(self, texts: List[str], true_labels: List[List[str]], 
                          threshold: float = 0.5) -> Dict[str, float]:
        """
        Evaluate multilabel classification performance.
        
        Args:
            texts (List[str]): List of input texts.
            true_labels (List[List[str]]): Ground truth label sets.
            threshold (float): Threshold for binary classification.
            
        Returns:
            Dict[str, float]: Evaluation metrics including exact match accuracy and per-class metrics.
        """
        predicted_labels, probabilities = self.predict_multilabel(texts, threshold)
        true_labels_encoded = self.encode_multilabel_targets(true_labels)
        
        # Calculate exact match accuracy
        exact_match = np.all(predicted_labels == true_labels_encoded.astype(int), axis=1)
        overall_accuracy = np.mean(exact_match) * 100
        
        # Calculate per-class accuracy
        per_class_accuracy = {}
        for i, class_label in self.id2label.items():
            true_class = true_labels_encoded[:, i]
            pred_class = predicted_labels[:, i]
            acc = accuracy_score(true_class, pred_class) * 100
            per_class_accuracy[class_label] = acc
        
        # Calculate macro-averaged F1 score
        f1_macro = f1_score(true_labels_encoded, predicted_labels, average='macro') * 100
        
        return {
            'overall_accuracy': overall_accuracy,
            'per_class_accuracy': per_class_accuracy,
            'f1_score_macro': f1_macro,
            'predictions': predicted_labels.tolist(),
            'probabilities': probabilities.tolist(),
            'true_labels': true_labels_encoded.tolist()
        }
