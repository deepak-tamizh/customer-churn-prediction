from fastapi.testclient import TestClient

from src.api import app
from tests.conftest import SAMPLE

client = TestClient(app)

def test_health():
    assert client.get("/health").json()["status"] == "ok"

def test_predict():
    body = client.post("/predict", json=SAMPLE).json()
    assert 0 <= body["churn_probability"] <= 1
    assert isinstance(body["will_churn"], bool)

def test_negative_tenure_rejected():
    assert client.post("/predict", json={**SAMPLE, "tenure": -5}).status_code == 422

def test_unknown_field_rejected():
    assert client.post("/predict", json={**SAMPLE, "abc": 1}).status_code == 422