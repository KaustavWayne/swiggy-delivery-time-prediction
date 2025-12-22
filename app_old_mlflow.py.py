# app.py
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import mlflow
import dagshub
import joblib
from sklearn.pipeline import Pipeline
from sklearn import set_config

set_config(transform_output="pandas")

# ---------------------------
# MLflow + DagsHub
# ---------------------------
dagshub.init(
    repo_owner="KaustavWayne",
    repo_name="swiggy-delivery-time-prediction",
    mlflow=True
)

mlflow.set_tracking_uri(
    "https://dagshub.com/KaustavWayne/swiggy-delivery-time-prediction.mlflow"
)

EXPERIMENT_NAME = "DVC Pipeline"

# ---------------------------
# Input Schema
# ---------------------------
class Data(BaseModel):
    age: float
    ratings: float
    weather: str
    traffic: str
    vehicle_condition: int
    type_of_order: str
    type_of_vehicle: str
    multiple_deliveries: float
    festival: str
    city_type: str
    is_weekend: int
    pickup_time_minutes: float
    order_time_of_day: str
    distance: float
    distance_type: str

# ---------------------------
# Load BEST model from runs
# ---------------------------
def load_latest_model():
    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT_NAME],
        order_by=["metrics.test_mae ASC"],
        max_results=1
    )

    if runs.empty:
        raise RuntimeError("No MLflow runs found")

    run_id = runs.iloc[0].run_id

    model_uri = f"runs:/{run_id}/model"
    print(f"Loading model from: {model_uri}")

    return mlflow.sklearn.load_model(model_uri)

# ---------------------------
# Build pipeline
# ---------------------------
model = load_latest_model()
preprocessor = joblib.load("models/preprocessor.joblib")

model_pipe = Pipeline([
    ("preprocess", preprocessor),
    ("model", model)
])

# ---------------------------
# FastAPI
# ---------------------------
app = FastAPI(title="Swiggy Delivery Time Prediction")

@app.get("/")
def home():
    return {"status": "API is running"}

@app.post("/predict")
def predict(data: Data):
    df = pd.DataFrame([data.dict()])
    pred = model_pipe.predict(df)[0]
    return {"delivery_time_minutes": float(pred)}
