import sys

import joblib
import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = MlflowClient()
NAME = "churn-model"

version = sys.argv[1]  # registry version to make live
mv = client.get_model_version(NAME, version)
model = mlflow.sklearn.load_model(f"models:/{NAME}/{version}")
joblib.dump({"model": model, "threshold": float(mv.tags["threshold"]),
             "version": version}, "models/model.joblib")
client.set_registered_model_alias(NAME, "champion", version)
print("champion is now version", version)