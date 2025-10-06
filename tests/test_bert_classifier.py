"""
Unit tests for BERT classifier module.
"""

import unittest
import numpy as np
from unittest.mock import Mock, patch
import sys
import os

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from bert_classifier import BERTClassifier, MultiLabelBERTClassifier


class TestBERTClassifier(unittest.TestCase):
    """Test cases for BERTClassifier class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.sample_texts = [
            "I love this movie!",
            "This is terrible.",
            "Amazing experience!",
            "Not good at all."
        ]
        self.sample_labels = [1, 0, 1, 0]  # 1 = positive, 0 = negative
    
    @patch('bert_classifier.BertTokenizer')
    @patch('bert_classifier.BertForSequenceClassification')
    def test_init(self, mock_model, mock_tokenizer):
        """Test BERTClassifier initialization."""
        classifier = BERTClassifier()
        
        # Verify tokenizer and model were initialized
        mock_tokenizer.from_pretrained.assert_called_once_with("bert-base-uncased")
        mock_model.from_pretrained.assert_called_once()
    
    @patch('bert_classifier.BertTokenizer')
    @patch('bert_classifier.BertForSequenceClassification')
    def test_tokenize_texts(self, mock_model, mock_tokenizer):
        """Test text tokenization."""
        # Mock tokenizer
        mock_tokenizer_instance = Mock()
        mock_tokenizer.from_pretrained.return_value = mock_tokenizer_instance
        
        mock_inputs = {
            'input_ids': Mock(),
            'attention_mask': Mock()
        }
        mock_tokenizer_instance.return_value = mock_inputs
        
        classifier = BERTClassifier()
        result = classifier.tokenize_texts(self.sample_texts)
        
        # Verify tokenizer was called with correct parameters
        mock_tokenizer_instance.assert_called_once()
    
    @patch('bert_classifier.BertTokenizer')
    @patch('bert_classifier.BertForSequenceClassification')
    def test_predict_binary_sentiment(self, mock_model, mock_tokenizer):
        """Test binary sentiment prediction."""
        # Mock model and tokenizer
        mock_model_instance = Mock()
        mock_model_instance.eval.return_value = None
        mock_model_instance.to.return_value = None
        mock_model_instance.return_value.logits = Mock()
        
        mock_model.from_pretrained.return_value = mock_model_instance
        
        classifier = BERTClassifier()
        
        # Mock the predict method
        with patch.object(classifier, 'predict') as mock_predict:
            mock_predict.return_value = (
                np.array([1, 0, 1, 0]),  # predicted classes
                np.array([[0.1, 0.9], [0.8, 0.2], [0.2, 0.8], [0.7, 0.3]])  # confidence scores
            )
            
            results = classifier.predict_binary_sentiment(self.sample_texts)
            
            # Verify results structure
            self.assertEqual(len(results), len(self.sample_texts))
            for result in results:
                self.assertIn('text', result)
                self.assertIn('predicted_label', result)
                self.assertIn('confidence', result)
                self.assertIn('class_probabilities', result)
                self.assertIn(result['predicted_label'], ['Positive', 'Negative'])


class TestMultiLabelBERTClassifier(unittest.TestCase):
    """Test cases for MultiLabelBERTClassifier class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.label2id = {'class_a': 0, 'class_b': 1, 'class_c': 2}
        self.id2label = {0: 'class_a', 1: 'class_b', 2: 'class_c'}
        self.sample_labels = [['class_a', 'class_b'], ['class_c'], ['class_a', 'class_c']]
    
    @patch('bert_classifier.BertTokenizer')
    @patch('bert_classifier.BertForSequenceClassification')
    def test_init_multilabel(self, mock_model, mock_tokenizer):
        """Test MultiLabelBERTClassifier initialization."""
        classifier = MultiLabelBERTClassifier(
            label2id=self.label2id,
            id2label=self.id2label
        )
        
        # Verify initialization
        self.assertEqual(classifier.label2id, self.label2id)
        self.assertEqual(classifier.id2label, self.id2label)
    
    @patch('bert_classifier.BertTokenizer')
    @patch('bert_classifier.BertForSequenceClassification')
    def test_encode_multilabel_targets(self, mock_model, mock_tokenizer):
        """Test multilabel target encoding."""
        classifier = MultiLabelBERTClassifier(
            label2id=self.label2id,
            id2label=self.id2label
        )
        
        encoded = classifier.encode_multilabel_targets(self.sample_labels)
        
        # Verify encoding shape
        self.assertEqual(encoded.shape, (len(self.sample_labels), len(self.label2id)))
        
        # Verify encoding values
        expected = np.array([
            [1, 1, 0],  # ['class_a', 'class_b']
            [0, 0, 1],  # ['class_c']
            [1, 0, 1]   # ['class_a', 'class_c']
        ])
        np.testing.assert_array_equal(encoded, expected)


if __name__ == '__main__':
    unittest.main()
