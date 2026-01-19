# Customer Happiness Prediction (Machine Learning Project)

## Problem Statement
Predict customer satisfaction (Is_Happy) for a telecom company using pricing,
usage, and subscription details.

## Key Highlights
- Domain-driven feature engineering
- Logical target variable creation
- Random Forest classification
- REST API using FastAPI

## Tech Stack
Python, Pandas, Scikit-learn, FastAPI

## How to Run
pip install -r requirements.txt
python src/train_model.py
uvicorn api.app:app --reload
