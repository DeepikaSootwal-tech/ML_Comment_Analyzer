# Sentiment Analysis Project

A machine learning application for sentiment classification using multiple datasets and models. This project analyzes text to predict sentiment as positive or negative using Logistic Regression and Naive Bayes models.

## Overview

This sentiment analysis system combines data from three popular sources:

- **IMDB Dataset**: Movie review sentiments
- **Toxic Comments Dataset**: Toxic comment classification
- **Twitter Dataset**: Tweet sentiment analysis

The models are trained on preprocessed text data and can predict sentiment for new text inputs through a Streamlit web interface.

## Features

- 📊 Multi-dataset training (IMDB, Toxic Comments, Twitter)
- 🤖 Multiple classification models (Logistic Regression, Naive Bayes)
- 🧹 Advanced text preprocessing (HTML removal, special character cleaning, lowercasing)
- 🎯 TF-IDF vectorization for feature extraction
- 💾 Saved models for quick inference
- 🌐 Interactive web interface with Streamlit

## Project Structure

```
sentiment/
├── app.py                          # Streamlit web application
├── preprocessing.ipynb             # Jupyter notebook with data processing & model training
├── vectorizer.pkl                  # Trained TF-IDF vectorizer
├── model.pkl                       # Trained Logistic Regression model
├── README.md                       # Project documentation
└── dataset/
    ├── review_dataset/
    │   └── IMDB Dataset.csv
    ├── toxic_dataset/
    │   └── toxic_comment_classification.csv
    └── twitter_dataset/
        ├── twitter_training.csv
        └── twitter_validation.csv
```

## Installation

### Prerequisites

- Python 3.7+
- pip

### Setup

1. Clone or download the project:

```bash
cd sentiment
```

2. Create a virtual environment:

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit
```

## Usage

### Running the Streamlit App

```bash
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`

### Using the Notebook

To retrain models or explore the data:

```bash
jupyter notebook preprocessing.ipynb
```

## Datasets

### IMDB Dataset

- 50,000 movie reviews with binary sentiment labels
- Features: review text, sentiment (positive/negative)

### Toxic Comments Dataset

- Classification of toxic vs. non-toxic comments
- Features: comment text, toxicity labels

### Twitter Dataset

- Tweet sentiments across multiple entities
- Split into training and validation sets
- Contains positive and negative sentiment labels

## Model Details

### Preprocessing Pipeline

1. HTML tag removal
2. Special character removal
3. Lowercasing
4. Whitespace normalization

### Vectorization

- **Method**: TF-IDF (Term Frequency-Inverse Document Frequency)
- **Max Features**: 10,000

### Models Trained

1. **Logistic Regression** (Best Model)
   - Used for final predictions
   - Saved as `model.pkl`

2. **Naive Bayes**
   - Compared for performance benchmarking

### Performance

- Both models are evaluated using accuracy and classification reports
- Models are trained on combined, stratified dataset for balanced learning

## API

### Predict Sentiment

```python
from predict_comment import predict_comment

result = predict_comment("This movie was amazing!")
print(result)  # Output: 'positive' or 'negative'
```

## How It Works

1. **Data Loading**: Three CSV datasets are loaded and preprocessed
2. **Text Cleaning**: Text undergoes standardization and cleaning
3. **Vectorization**: Cleaned text is converted to TF-IDF vectors
4. **Model Training**: Logistic Regression and Naive Bayes models are trained
5. **Prediction**: New text inputs are vectorized and classified

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
streamlit
```

## Future Improvements

- [ ] Add Deep Learning models (LSTM, Transformers)
- [ ] Implement cross-validation for better evaluation
- [ ] Add batch prediction capability
- [ ] Deploy to cloud platform
- [ ] Add confidence scores for predictions
- [ ] Support for multilingual sentiment analysis
- [ ] Model explainability features (LIME, SHAP)

## License

This project is open source and available for educational purposes.

## Author

Created as a sentiment analysis learning project.

---

**Last Updated**: April 2026
