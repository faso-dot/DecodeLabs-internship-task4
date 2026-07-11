# Project 4 (Optional) — NLP & Sentiment Analysis

**DecodeLabs Data Science Industrial Training — Batch 2026**

Builds a strict text pre-processing pipeline, converts product reviews into
TF-IDF vectors, and trains a Naive Bayes (and SVM) classifier to predict
Positive vs. Negative sentiment — following the training kit's 5-step
production pipeline.

> **This project is marked optional in the training kit.** Certification
> requirements were already met after Project 3; this adds the "Natural
> Language Processing & Unstructured Data Handling" skill badge.

## ⚠️ About the dataset

The e-commerce dataset used for Projects 1–3 (`Dataset_for_Data_Analytics.xlsx`)
is **transactional** (OrderID, Product, Price, etc.) and contains **no review
text**, so it cannot be used for sentiment classification directly.

`generate_reviews.py` builds a **synthetic** product-review dataset
(`data/product_reviews.csv`, 300 reviews, balanced Positive/Negative) using
the real product catalog from that dataset (Monitor, Phone, Tablet, Chair,
Printer, Laptop, Desk), so the exercise stays contextually connected to the
earlier projects. The review *text* itself is template-generated for this
exercise — this is disclosed here and in the notebook.

## Project structure

```
project4-sentiment-analysis/
├── data/
│   └── product_reviews.csv          # synthetic, labeled product reviews
├── notebooks/
│   └── sentiment_analysis.ipynb     # full pipeline, run top to bottom
├── outputs/
│   ├── naive_bayes_model.joblib
│   ├── tfidf_vectorizer.joblib
│   └── test_predictions.csv
├── generate_reviews.py              # regenerate the synthetic dataset
├── requirements.txt
└── README.md
```

## How to run

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/sentiment_analysis.ipynb
```

Run every cell top to bottom. The first code cell downloads the required
NLTK resources (punkt, stopwords, wordnet, POS tagger) automatically.

## Key concepts covered (from the training kit)

| Step | Technique | Why |
|---|---|---|
| Stop-Words | Custom stop-word set with negations (`not`, `never`, ...) removed | Default NLTK stopword lists strip "not", silently flipping sentiment |
| Lemmatization | POS-guided `WordNetLemmatizer` | Stemming produces non-words; lemmatization needs the correct POS tag to reduce verbs/adjectives correctly |
| Vectorization | `TfidfVectorizer` with unigrams + bigrams, `max_features=5000`, `min_df=2` | Captures phrases like "not good"; bounds vocabulary to avoid memory blow-up |
| Storage | SciPy CSR sparse matrix (scikit-learn default) | Avoids storing a mostly-zero dense matrix in memory |
| Model | `MultinomialNB` (Laplace smoothing, `alpha=1.0`) + `LinearSVC` alternative | Balanced classes suit MultinomialNB; SVM shown as the PDF's alternative option |

## Honest limitation

Section 5 of the notebook stress-tests negation handling on unseen,
hand-written reviews. On this small synthetic dataset, Naive Bayes and SVM
sometimes disagree on genuinely hard double-negation cases (e.g. *"not bad"*
meaning positive). This is flagged and discussed directly in the notebook
rather than hidden — it's a real, useful finding about the limits of the
stop-word fix on limited training data, not a bug.

## Author

Sowmya — DecodeLabs Data Science Industrial Training, Batch 2026
