import mlflow
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def cv_metrics(model, X, y, threshold=0.5):
    # each customer is scored by a model that never saw them
    proba = cross_val_predict(model, X, y, cv=CV, method="predict_proba")[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "cv_precision": precision_score(y, pred),
        "cv_recall": recall_score(y, pred),
        "cv_f1": f1_score(y, pred),
        "cv_roc_auc": roc_auc_score(y, proba),
    }

def log_run(name, model, params, metrics):
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("churn")
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, name="model", code_paths=["src"],
                                 serialization_format="cloudpickle")