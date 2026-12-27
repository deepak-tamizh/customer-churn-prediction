import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score
from sklearn.model_selection import GridSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.data import load_split
from src.features import build_preprocessor
from src.tracking import CV, cv_metrics, log_run

X_train, _, y_train, _ = load_split()  # test set stays untouched

CANDIDATES = {
    "logreg": (LogisticRegression(max_iter=2000),
               {"C": [0.01, 0.1, 1, 10], "class_weight": [None, "balanced"]}),
    "random_forest": (RandomForestClassifier(n_estimators=300, random_state=42,
                                             class_weight="balanced"),
                      {"max_depth": [5, 10, None], "min_samples_leaf": [5, 20]}),
    "xgboost": (XGBClassifier(random_state=42, eval_metric="logloss"),
                {"n_estimators": [100, 300], "max_depth": [2, 4],
                 "learning_rate": [0.03, 0.1], "scale_pos_weight": [1, 3]}),
}

for name, (estimator, grid) in CANDIDATES.items():
    pipe = Pipeline([("prep", build_preprocessor()), ("model", estimator)])
    search = GridSearchCV(pipe, {f"model__{k}": v for k, v in grid.items()},
                          scoring="roc_auc", cv=CV, n_jobs=-1)
    search.fit(X_train, y_train)
    best = search.best_estimator_

    # highest threshold that still gives recall >= 0.78 (a margin above 0.75)
    proba = cross_val_predict(best, X_train, y_train, cv=CV, method="predict_proba")[:, 1]
    threshold = next(round(float(t), 2) for t in np.arange(0.90, 0.0, -0.01)
                     if recall_score(y_train, proba >= t) >= 0.78)

    metrics = cv_metrics(best, X_train, y_train, threshold)
    params = {"model": name, "threshold": threshold, **search.best_params_}
    log_run(name, best, params, metrics)
    print(name, threshold, {k: round(float(v), 3) for k, v in metrics.items()})