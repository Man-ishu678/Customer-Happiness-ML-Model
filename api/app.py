from fastapi import FastAPI
import joblib
import pandas as pd
import json

app = FastAPI(title="Customer Happiness Prediction API")

model = joblib.load("models/random_forest_model.pkl")
scaler = joblib.load("models/scaler.pkl")

with open("models/feature_columns.json") as f:
    FEATURE_COLUMNS = json.load(f)


@app.get("/")
def home():
    return {"message": "API is running"}


@app.post("/predict")
def predict(data: dict):
    df = pd.DataFrame([data])

    # Ensure all expected columns exist
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = 0

    # Correct column order
    df = df[FEATURE_COLUMNS]

    # Scale numeric columns (same as training)
    numeric_cols = [
        "User_Age",
        "Plan_Duration_Months",
        "Monthly_Charge_USD",
        "Data_Usage_GB"
    ]
    df[numeric_cols] = scaler.transform(df[numeric_cols])

    prediction = model.predict(df)[0]

    return {"Is_Happy": int(prediction)}
