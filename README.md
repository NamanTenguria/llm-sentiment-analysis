# LLM Sentiment Analysis

A comprehensive sentiment analysis toolkit using BERT for various classification tasks including binary sentiment analysis, toxicity detection, and multilabel classification.

## 🚀 Features

- **Binary Sentiment Analysis**: Classify text as positive or negative sentiment
- **Toxicity Detection**: Identify toxic vs non-toxic content using the toxic-chat dataset
- **Multilabel Classification**: Handle multiple labels per text using URL classification dataset
- **Comprehensive Evaluation**: Detailed metrics including accuracy, precision, recall, and F1 scores
- **Easy-to-use API**: Simple interface for quick text classification
- **Extensible Design**: Modular architecture for easy customization

## 📋 Requirements

- Python 3.8+
- PyTorch 2.0+
- Transformers 4.30+
- Datasets 2.14+
- Scikit-learn 1.3+
- NumPy 1.24+

## 🛠️ Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/llm-sentiment-analysis.git
cd llm-sentiment-analysis
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## 📚 Quick Start

### Basic Sentiment Analysis

```python
from src.bert_classifier import BERTClassifier

# Initialize classifier
classifier = BERTClassifier(num_labels=2)

# Sample texts
texts = ["I love this movie!", "This is terrible."]

# Predict sentiments
results = classifier.predict_binary_sentiment(texts)

for result in results:
    print(f"Text: {result['text']}")
    print(f"Sentiment: {result['predicted_label']}")
    print(f"Confidence: {result['confidence']:.2f}")
```

### Toxicity Detection

```python
from src.bert_classifier import BERTClassifier
from src.data_loader import DatasetLoader

# Load dataset
texts, labels = DatasetLoader.load_toxic_chat_dataset(samples_per_class=50)

# Initialize classifier
classifier = BERTClassifier(num_labels=2)

# Evaluate
metrics = classifier.evaluate_binary_classification(texts, labels)
print(f"Accuracy: {metrics['accuracy']:.2f}%")
```

### Multilabel Classification

```python
from src.bert_classifier import MultiLabelBERTClassifier
from src.data_loader import DatasetLoader

# Load dataset
texts, labels, label2id = DatasetLoader.load_url_classification_dataset()

# Initialize classifier
id2label = {i: label for label, i in label2id.items()}
classifier = MultiLabelBERTClassifier(label2id=label2id, id2label=id2label)

# Evaluate
metrics = classifier.evaluate_multilabel(texts, labels)
print(f"Overall Accuracy: {metrics['overall_accuracy']:.2f}%")
```

## 🏃‍♂️ Running Examples

Run the complete example suite:

```bash
python src/examples.py
```

This will demonstrate:
1. Binary sentiment analysis
2. Toxicity detection evaluation
3. Multilabel classification
4. Custom evaluation with detailed metrics

## 📊 Model Performance

### Binary Sentiment Analysis
- **Dataset**: Custom sample data
- **Model**: BERT-base-uncased
- **Performance**: Varies based on domain-specific fine-tuning

### Toxicity Detection
- **Dataset**: Toxic-chat dataset (100 examples)
- **Model**: BERT-base-uncased
- **Performance**: ~46% accuracy (untrained model)

### Multilabel Classification
- **Dataset**: URL classification dataset (100 examples)
- **Model**: BERT-base-uncased with multilabel configuration
- **Performance**: Varies by class (e.g., 90% for class 'e', 33% for class 's')

## 🏗️ Project Structure

```
llm-sentiment-analysis/
├── src/
│   ├── __init__.py
│   ├── bert_classifier.py      # Main BERT classifier classes
│   ├── data_loader.py          # Dataset loading utilities
│   ├── evaluation.py           # Evaluation metrics and visualization
│   └── examples.py             # Example usage scripts
├── tests/                      # Unit tests (to be added)
├── data/                       # Data storage directory
├── config/                     # Configuration files
├── docs/                       # Documentation
├── requirements.txt            # Python dependencies
├── .gitignore                  # Git ignore file
└── README.md                   # This file
```

## 🔧 API Reference

### BERTClassifier

Main class for binary and multiclass classification tasks.

#### Methods

- `predict_binary_sentiment(texts)`: Predict sentiment labels
- `predict_toxicity(texts)`: Predict toxicity labels
- `evaluate_binary_classification(texts, labels)`: Evaluate binary classification
- `predict(texts)`: Generic prediction method

### MultiLabelBERTClassifier

Specialized class for multilabel classification tasks.

#### Methods

- `predict_multilabel(texts, threshold)`: Predict multiple labels
- `evaluate_multilabel(texts, labels, threshold)`: Evaluate multilabel performance
- `encode_multilabel_targets(labels)`: Encode labels to binary matrix

### DatasetLoader

Utility class for loading and preprocessing datasets.

#### Methods

- `load_toxic_chat_dataset()`: Load toxic-chat dataset
- `load_url_classification_dataset()`: Load URL classification dataset
- `create_sample_sentiment_data()`: Create sample data for testing

### ClassificationEvaluator

Comprehensive evaluation utilities.

#### Methods

- `evaluate_binary_classification()`: Binary classification metrics
- `evaluate_multiclass_classification()`: Multiclass metrics
- `evaluate_multilabel_classification()`: Multilabel metrics
- `plot_confusion_matrix()`: Visualization tools

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Hugging Face](https://huggingface.co/) for the Transformers library
- [Google Research](https://research.google/) for the BERT model
- [LMSYS](https://lmsys.org/) for the toxic-chat dataset
- [SNATS](https://huggingface.co/snats) for the URL classification dataset

## 📞 Support

If you encounter any issues or have questions:

1. Check the [Issues](https://github.com/yourusername/llm-sentiment-analysis/issues) page
2. Create a new issue with detailed information
3. Contact the maintainers

## 🔮 Future Enhancements

- [ ] Fine-tuning capabilities
- [ ] Support for other transformer models (RoBERTa, DistilBERT)
- [ ] Real-time inference API
- [ ] Model deployment utilities
- [ ] Advanced visualization tools
- [ ] Performance benchmarking suite
