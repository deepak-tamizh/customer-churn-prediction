import mlflow
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

from src.data import load_split

mlflow.set_tracking_uri("sqlite:///mlflow.db")
_, X_test, _, y_test = load_split()

def evaluate(run_name):
    run = mlflow.search_runs(
        experiment_names=["churn"],
        filter_string=f"tags.mlflow.runName = '{run_name}'",
        order_by=["start_time DESC"], max_results=1).iloc[0]
    model = mlflow.sklearn.load_model(f"runs:/{run.run_id}/model")
    threshold = float(run["params.threshold"])
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    m = {"precision": precision_score(y_test, pred),
         "recall": recall_score(y_test, pred),
         "f1": f1_score(y_test, pred),
         "roc_auc": roc_auc_score(y_test, proba)}
    print(run_name, {k: round(float(v), 3) for k, v in m.items()})
    print(confusion_matrix(y_test, pred))  # rows: actual, columns: predicted
    return m

prod = evaluate("production_baseline")
cand = evaluate("xgboost")

checks = {
    "recall >= 0.75": cand["recall"] >= 0.75,
    "recall gain >= 0.05": cand["recall"] - prod["recall"] >= 0.05,
    "precision >= 0.50": cand["precision"] >= 0.50,
    "f1 not below production": cand["f1"] >= prod["f1"],
    "roc_auc drop <= 0.01": prod["roc_auc"] - cand["roc_auc"] <= 0.01,
}
for name, ok in checks.items():
    print("PASS" if ok else "FAIL", name)