import os
import tempfile

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features import build_preprocessor

SAMPLE = dict(
    gender="Female", SeniorCitizen=0, Partner="No", Dependents="No", tenure=2,
    PhoneService="Yes", MultipleLines="No", InternetService="Fiber optic",
    OnlineSecurity="No", OnlineBackup="No", DeviceProtection="No",
    TechSupport="No", StreamingTV="No", StreamingMovies="No",
    Contract="Month-to-month", PaperlessBilling="Yes",
    PaymentMethod="Electronic check", MonthlyCharges=70.5, TotalCharges=141.0)

X = pd.DataFrame([SAMPLE, {**SAMPLE, "tenure": 60, "Contract": "Two year"}] * 5)
model = Pipeline([("prep", build_preprocessor()),
                  ("model", LogisticRegression())]).fit(X, [1, 0] * 5)

path = os.path.join(tempfile.mkdtemp(), "model.joblib")
joblib.dump({"model": model, "threshold": 0.5, "version": "test"}, path)
os.environ["MODEL_PATH"] = path