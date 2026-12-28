from typing import Literal

import os
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

YesNo = Literal["Yes", "No"]
Addon = Literal["Yes", "No", "No internet service"]

class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid")  # reject unknown fields

    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=120)
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Addon
    OnlineBackup: Addon
    DeviceProtection: Addon
    TechSupport: Addon
    StreamingTV: Addon
    StreamingMovies: Addon
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal["Electronic check", "Mailed check",
                           "Bank transfer (automatic)", "Credit card (automatic)"]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)

bundle = joblib.load(os.getenv("MODEL_PATH", "models/model.joblib"))
app = FastAPI(title="Churn Prediction API")

@app.get("/health")
def health():
    return {"status": "ok", "model_version": bundle["version"]}

@app.post("/predict")
def predict(customer: Customer):
    row = pd.DataFrame([customer.model_dump()])
    proba = float(bundle["model"].predict_proba(row)[0, 1])
    return {"churn_probability": round(proba, 3),
            "will_churn": proba >= bundle["threshold"],
            "model_version": bundle["version"]}