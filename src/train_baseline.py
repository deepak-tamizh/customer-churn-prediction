from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data import load_split
from src.features import build_preprocessor
from src.tracking import cv_metrics, log_run

X_train, _, y_train, _ = load_split()  # test set stays untouched

model = Pipeline([
    ("prep", build_preprocessor(engineer=False)),
    ("model", LogisticRegression(max_iter=1000)),
])
metrics = cv_metrics(model, X_train, y_train)
model.fit(X_train, y_train)
log_run("production_baseline", model, {"model": "logreg", "threshold": 0.5}, metrics)
print({k: round(float(v), 3) for k, v in metrics.items()})