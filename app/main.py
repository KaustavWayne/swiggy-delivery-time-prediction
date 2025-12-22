from fastapi import FastAPI, HTTPException
import pandas as pd

from app.schemas import DeliveryRequest, DeliveryResponse
from app.model_loader import model, preprocessor

app = FastAPI(
    title="Swiggy Delivery Time Predictor",
    version="1.0.0"
)

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=DeliveryResponse)
def predict(req: DeliveryRequest):
    try:
        # Convert request → DataFrame
        df = pd.DataFrame([req.dict()])

        # 🔥 Normalize categorical columns (same as training)
        str_cols = [
            "weather",
            "traffic",
            "type_of_order",
            "type_of_vehicle",
            "festival",
            "city_type",
            "order_time_of_day",
            "distance_type",
        ]

        for col in str_cols:
            df[col] = df[col].str.strip().str.lower()

        # Ensure integer columns
        int_cols = [
            "vehicle_condition",
            "multiple_deliveries",
            "is_weekend"
        ]
        for col in int_cols:
            df[col] = df[col].astype(int)

        # Preprocess
        X = preprocessor.transform(df)

        # Predict
        pred = model.predict(X)

        return {
            "delivery_time_minutes": float(pred[0])
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )
