# 🎬 IMDB Sentiment Analysis | NLP Project

A Natural Language Processing (NLP) project focused on classifying IMDB movie reviews as **positive or negative** using different text representation techniques and machine learning models.

In this project, I explored three approaches — **TF-IDF, Word2Vec, and BERT embeddings** — to understand how different ways of representing text affect sentiment classification performance.

Rather than assuming that a more advanced model would always perform better, I wanted to compare their actual performance using the same dataset and evaluation metrics.

The best-performing approach in this experiment was **TF-IDF with Logistic Regression**, achieving **89.20% accuracy and an 89.26% F1-score**.

## 📌 Project Overview

The project uses the IMDB Movie Reviews dataset, containing 50,000 movie reviews equally divided into positive and negative sentiment classes.

The main objective was to process raw text, transform reviews into numerical representations, train classification models, and evaluate how different NLP techniques perform on the same sentiment analysis task.

### ✨ Key Highlights

- Worked with 50,000 IMDB movie reviews.
- Performed text cleaning and preprocessing.
- Implemented TF-IDF with Logistic Regression.
- Trained Word2Vec using the Skip-gram architecture.
- Extracted contextual embeddings using pretrained BERT.
- Compared all three approaches using classification metrics.
- Performed error analysis to examine incorrect predictions.
- Achieved **89.20% test accuracy** using TF-IDF.

## 📂 Dataset

The dataset was loaded using the Hugging Face `datasets` library.

**Dataset:** [IMDB Movie Reviews](https://huggingface.co/datasets/stanfordnlp/imdb)

| Dataset Information | Details |
|---|---:|
| Total Reviews | 50,000 |
| Positive Reviews | 25,000 |
| Negative Reviews | 25,000 |
| Training Samples | 25,000 |
| Testing Samples | 25,000 |
| Classes | 2 |

The dataset contains no missing values in the loaded review and label columns.

### 📊 Sentiment Distribution

The dataset contains an equal number of positive and negative reviews, providing a balanced classification dataset.

## 🔄 Project Workflow

The project follows these main steps:

1. Load the IMDB dataset.
2. Explore the dataset and sentiment distribution.
3. Clean and preprocess movie reviews.
4. Split the data into training, validation, and testing sets.
5. Generate text representations using three approaches.
6. Train Logistic Regression classifiers.
7. Evaluate and compare model performance.
8. Analyze incorrect predictions.

## 🧹 Text Preprocessing

Before training the models, I applied several text-cleaning steps to prepare the reviews.

The preprocessing included:

- Converting text to lowercase.
- Removing HTML tags and HTML entities.
- Removing URLs.
- Removing unnecessary punctuation.
- Removing extra spaces.
- Tokenizing text for Word2Vec.

After preprocessing, the data was divided into:

- **Training set:** 20,000 reviews
- **Validation set:** 5,000 reviews
- **Testing set:** 25,000 reviews

## 🧠 Approaches and Models

I implemented three different approaches to represent movie reviews as numerical features.

### 1️⃣ TF-IDF with Logistic Regression

TF-IDF (Term Frequency-Inverse Document Frequency) represents text based on the importance of words and phrases within the documents.

**Configuration:**

- Maximum features: 50,000
- N-gram range: (1, 2)
- Minimum document frequency: 2
- Maximum document frequency: 0.95
- Classifier: Logistic Regression
- Maximum iterations: 1,000

This approach provided a strong baseline for sentiment classification.

**📊 Confusion Matrix**

### 2️⃣ Word2Vec with Logistic Regression

Word2Vec was trained using the Skip-gram architecture to learn word embeddings from the training reviews.

**Configuration:**

- Vector size: 100
- Context window: 5
- Minimum word count: 2
- Training epochs: 10
- Architecture: Skip-gram (`sg=1`)
- Classifier: Logistic Regression

To represent each review, I calculated the average of its available word vectors.

This approach helped explore semantic relationships between words, although averaging embeddings can lose word order and some contextual information.

**📊 Confusion Matrix**

### 3️⃣ BERT Embeddings with Logistic Regression

For the third approach, I used the pretrained `bert-base-uncased` model from Hugging Face Transformers.

Instead of training BERT from scratch, I extracted contextual embeddings from the pretrained model and used them as features for a Logistic Regression classifier.

**Configuration:**

- Pretrained model: `bert-base-uncased`
- Tokenizer: AutoTokenizer
- Model: AutoModel
- Maximum sequence length: 256
- Batch size: 32
- Classifier: Logistic Regression

BERT generates contextual representations by considering surrounding words, making it different from traditional frequency-based representations and Word2Vec embeddings.

**📊 Confusion Matrix**

## 📈 Model Performance Comparison

All three approaches were evaluated on the same held-out test set using:

- Accuracy
- Precision
- Recall
- F1-Score

### 📊 Evaluation Results

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| TF-IDF | **89.20%** | 88.80% | 89.73% | **89.26%** |
| Word2Vec | 85.15% | 85.87% | 84.14% | 85.00% |
| BERT | 86.64% | 86.76% | 86.36% | 86.55% |

### 🏆 Best Performing Approach: TF-IDF

TF-IDF achieved the highest accuracy and F1-score among the three approaches in this experiment.

One interesting observation was that the traditional TF-IDF approach performed better than the embedding-based approaches on this particular dataset and experimental setup.

This does not mean TF-IDF is always better than BERT. The results depend on the dataset, preprocessing, model configuration, and training approach.

### 📉 Performance Visualization

## 🔍 Error Analysis

I also examined incorrectly classified reviews to better understand where the models struggled.

For the TF-IDF model, the notebook identified **2,699 incorrect predictions** on the test set.

Some common challenges in sentiment classification include:

- Sarcasm and irony.
- Negation and phrases with opposite meanings.
- Reviews containing mixed positive and negative opinions.
- Context-dependent expressions.

For example, a phrase such as "not bad" may be difficult to classify correctly if the model does not capture the meaning of the complete expression.

## 🛠️ Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Gensim
- PyTorch
- Hugging Face Datasets
- Hugging Face Transformers
- Google Colab 

## 📁 Project Structure

```text
imdb-sentiment-analysis/
│
├── results/
│   ├── sentiment_distribution.png
│   ├── tfidf_confusion_matrix.png
│   ├── word2vec_confusion_matrix.png
│   ├── bert_confusion_matrix.png
│   └── model_performance_comparison.png
│
├── imdb_sentiment_analysis.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## 🎓 What I Learned

Working on this project helped me understand how different NLP techniques represent text and how those representations affect classification performance.

Some of the key things I learned include:

- Preparing raw text for machine learning.
- Understanding TF-IDF and n-gram features.
- Training Word2Vec with the Skip-gram architecture.
- Working with pretrained BERT models.
- Extracting contextual embeddings using Transformers.
- Evaluating classification models using multiple metrics.
- Comparing model performance and analyzing incorrect predictions.

One of my main takeaways was that a more complex model does not automatically produce better results. Comparing different approaches through actual experiments is an important part of building reliable machine learning solutions.

---

### 🎯 Project Focus

A hands-on NLP project exploring text representation, sentiment classification, model evaluation, and comparative analysis using Python and machine learning.
