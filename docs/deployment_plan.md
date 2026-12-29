# Deployment and Rollback Plan (local practice setup)

## Deploy
1. Confirm approval and passing CI
2. Build a new image tag: docker build -t churn-api:<tag> .
3. Run it, then check /health and one /predict request

## Monitor
- API errors and failed health checks
- Share of customers flagged (about 40% on the test set)
- Recall and precision, once real churn outcomes are known

## Roll back if
- Health checks or predictions fail
- Flagged share moves outside 30-50%
- Recall on real outcomes falls below 0.75

## How
Run the previous image. If none exists, run
python -m src.rollback <version>, rebuild and restart.