# Customer Churn Prediction

Self-directed, industry-style project, built with AI guidance.

## Problem
Find customers likely to leave. Recall matters most.

## Architecture
IBM Telco data (DVC) → scikit-learn pipeline → MLflow tracking and
registry → FastAPI → Docker. Tests run in GitHub Actions.

## Results (test set, 1,409 customers)
| Metric | Baseline | XGBoost |
|---|---|---|
| Recall | 0.559 | 0.781 |
| Precision | 0.657 | 0.514 |
| F1 | 0.604 | 0.620 |
| ROC-AUC | 0.842 | 0.845 |

Trade-off: 83 more churners caught, 167 more false alarms.
The recall gain comes mainly from imbalance handling and threshold.

## Setup (Windows, Python 3.11)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
mkdir data\raw -Force
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv" -OutFile "data\raw\telco_churn.csv"
python -m src.train_baseline
python -m src.train_models
python -m src.register
python -m pytest
docker build -t churn-api:1.0 .
docker run -p 8000:8000 churn-api:1.0
```

## API
- GET /health: status and model version
- POST /predict: churn probability and decision
- Docs: http://127.0.0.1:8000/docs

## More
- [Evaluation report](docs/evaluation_report.md)
- [Deployment and rollback plan](docs/deployment_plan.md)