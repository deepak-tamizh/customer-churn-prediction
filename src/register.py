from pathlib import Path

import joblib
import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = MlflowClient()
NAME = "churn-model"

def register(run_name):
    run = mlflow.search_runs(
        experiment_names=["churn"],
        filter_string=f"tags.mlflow.runName = '{run_name}'",
        order_by=["start_time DESC"], max_results=1).iloc[0]
    version = mlflow.register_model(f"runs:/{run.run_id}/model", NAME).version
    client.set_model_version_tag(NAME, version, "threshold", run["params.threshold"])
    return version, float(run["params.threshold"])

old, _ = register("production_baseline")
new, threshold = register("xgboost")
client.set_registered_model_alias(NAME, "previous", old)
client.set_registered_model_alias(NAME, "champion", new)

# export the approved model for the API
Path("models").mkdir(exist_ok=True)
model = mlflow.sklearn.load_model(f"models:/{NAME}@champion")
joblib.dump({"model": model, "threshold": threshold, "version": new},
            "models/model.joblib")
print("champion:", new, "previous:", old, "threshold:", threshold)