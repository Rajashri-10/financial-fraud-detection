Financial Fraud Detection System

An end-to-end Machine Learning system for detecting fraudulent credit card transactions using imbalanced learning techniques and real-time API deployment.

Project Overview

Financial institutions process millions of transactions daily. Detecting fraudulent transactions in real time is critical to prevent financial loss.

This project builds a production-ready fraud detection system using:

SMOTE for handling class imbalance

XGBoost for high-performance classification

Recall-focused optimization

FastAPI for real-time predictions

Docker for containerized deployment

Dataset

Dataset: Credit Card Fraud Detection Dataset

Total Transactions: 284,807

Fraud Cases: 492 (~0.17%)

Features:

Time

V1 – V28 (PCA-transformed features)

Amount

Target Column: Class

0 → Non-Fraud

1 → Fraud

This dataset is highly imbalanced, making recall optimization essential.

 Problem Statement

Develop a fraud detection model that:

Handles extreme class imbalance

Minimizes false negatives (missed fraud cases)

Maximizes recall

Supports real-time prediction through an API

Tech Stack

Python 3.11

Pandas

NumPy

Scikit-learn

XGBoost

Imbalanced-learn (SMOTE)

FastAPI

Uvicorn

Docker

Git & GitHub

 Project Structure
financial-fraud-detection/
│
├── data/
│   └── raw/creditcard.csv
│
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── api/
│   └── main.py
│
├── models/
├── main.py
├── requirements.txt
├── Dockerfile
└── README.md

 Machine Learning Pipeline

Load dataset

Train-test split (80/20 with stratification)

Scale Amount feature

Apply SMOTE on training data only

Train XGBoost classifier

Evaluate using:

Confusion Matrix

Precision

Recall

F1-score

ROC-AUC

Save trained model and scaler

Model Performance

Recall (Fraud Detection Rate): ~89%

ROC-AUC Score: ~0.98

Strong ability to detect fraudulent transactions

Low false negative rate

API Usage

Start the API server:

uvicorn api.main:app --reload


Open Swagger UI:

http://127.0.0.1:8000/docs


Use the /predict endpoint to test real-time fraud detection.

Docker Deployment

Build Docker image:

docker build -t fraud-detection .


Run container:

docker run -p 8000:8000 fraud-detection


Access API at:

http://localhost:8000/docs

Key Learnings

Handling imbalanced datasets using SMOTE

Avoiding data leakage

Recall-focused fraud modeling

Threshold tuning

Building production-ready ML systems

Deploying ML models via REST APIs

Containerizing applications with Docker