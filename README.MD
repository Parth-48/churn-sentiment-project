# Real-Time E-Commerce Customer Churn & Sentiment Engine

An end-to-end ML system that blends **structured behavioral data** with **unstructured
review text** to predict customer churn — combining NLP, unsupervised segmentation,
ensemble modeling, and a live scoring dashboard.

## Overview

| | |
|---|---|
| **Problem** | Predict which e-commerce customers are likely to churn, using both their behavior and how they write about their experience |
| **Data** | Two real public datasets — 5,630 customers with genuine churn labels, 22,634 real product reviews |
| **Approach** | NLP sentiment model → behavioral clustering → stacked ensemble → live dashboard |
| **Result** | 0.989 ROC-AUC churn classifier, deployed as a real-time scoring app |

## Architecture

```
Review Text ──► TF-IDF ──► Sentiment Classifier ──► 1-5 sentiment score ─┐
                                                                          ├──► Stacking Classifier ──► Churn Risk Score
Behavioral Data ──► PCA/t-SNE ──► K-Means ──► Persona ───────────────────┘
```

1. **NLP**: TF-IDF features → Logistic Regression, predicting a continuous 1–5 sentiment
   score from review text (benchmarked against a self-trained Word2Vec embedding baseline)
2. **Segmentation**: PCA for dimensionality reduction, K-Means (vs. DBSCAN) to cluster
   customers into behavioral personas, purely from behavior — no label leakage
3. **Ensemble**: Random Forest + XGBoost + sentiment-LR blended via a Stacking Classifier
4. **Serving**: Streamlit dashboard for real-time single-customer risk scoring, plus
   portfolio-wide browsing and model diagnostics
5. **Deployment**: Dockerized, with guides for both AWS EC2 and GCP Cloud Run

## Key Results

| Model | ROC-AUC | Notes |
|---|---|---|
| Sentiment score alone | 0.487 | Near-random — see limitation below |
| Random Forest | 0.953 | Behavioral features only |
| XGBoost | **0.990** | Strongest single model |
| Voting Classifier | 0.971 | |
| **Stacking Classifier** | 0.989 | Final production model |

Sentiment (TF-IDF) beat a self-trained Word2Vec baseline for review scoring (macro-F1
0.46 vs. 0.41) — expected on a corpus this size, since embeddings need far more data to
learn genuinely useful vectors from scratch.

## A note on the data — read this before the results

The two datasets don't share a customer key (this combination doesn't exist publicly),
and the churn dataset skews electronics purchases while the review corpus is
clothing-only. Sentiment scores are attached to churn customers via a **documented
synthetic linkage** (`SatisfactionScore`/`Complain` matched to review sentiment), not a
real per-customer review. This is stated plainly, not glossed over — and it's *why* the
sentiment feature scores near-random alone: it's a proxy signal, and the honest result is
part of the story, not a flaw to hide.

## Project Structure

```
churn_sentiment_project/
├── data/                    
├── src/               
│   ├── 01_data_cleaning.ipynb
│   ├── 02_nlp_sentiment.ipynb
│   ├── 03_clustering_personas.ipynb
│   └── 04_stacking_classifier.ipynb
├── models/                  
├── dashboard/app.py          
├── deploy/DEPLOYMENT.md      
├── Dockerfile / docker-compose.yml / .dockerignore
└── requirements.txt / requirements-dashboard.txt
```

## Run It

```bash
# Local development
pip install -r requirements.txt
jupyter notebook notebooks/01_data_cleaning.ipynb   # or run 01→04 in order

# Dashboard
cd dashboard && streamlit run app.py

# Docker
docker compose up --build   # http://localhost:8501
```

Render Deployment https://churn-sentiment-project.onrender.com

## Datasets

- [E-Commerce Customer Churn](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction) — 5,630 customers, real binary churn label
- [Women's E-Commerce Clothing Reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) — 23,486 real reviews, 1–5 rating
