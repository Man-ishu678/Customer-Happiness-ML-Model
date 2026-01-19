import pandas as pd
import joblib
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

from data_preprocessing import preprocess
from feature_engineering import add_features, create_target


# ===============================
# 1. LOAD DATA
# ===============================
df = pd.read_csv("data/raw/customer_dataset.csv")

df = preprocess(df)
df = add_features(df)
df = create_target(df)


# ===============================
# 2. SPLIT FEATURES & TARGET
# ===============================
X = df.drop(columns=["Is_Happy"])
y = df["Is_Happy"]


# ===============================
# 3. TRAIN-TEST SPLIT
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ===============================
# 4. SCALE NUMERIC FEATURES (KEEP COLUMNS!)
# ===============================
numeric_cols = [
    "User_Age",
    "Plan_Duration_Months",
    "Monthly_Charge_USD",
    "Data_Usage_GB"
]

scaler = StandardScaler()

X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])


# ===============================
# 5. TRAIN MODEL
# ===============================
model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)


# ===============================
# 6. SAVE ARTIFACTS (CRITICAL)
# ===============================
joblib.dump(model, "models/random_forest_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

# Save feature order for inference
with open("models/feature_columns.json", "w") as f:
    json.dump(list(X_train.columns), f)

print("✅ Model, scaler, and feature columns saved successfully.")
