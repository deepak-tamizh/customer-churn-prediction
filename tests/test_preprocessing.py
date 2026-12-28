import pandas as pd

from src.data import clean
from src.features import add_features, build_preprocessor
from tests.conftest import SAMPLE, X

def test_clean_fills_blank_total_and_drops_id():
    df = clean(pd.DataFrame([{**SAMPLE, "customerID": "A1", "TotalCharges": " "}]))
    assert df["TotalCharges"].iloc[0] == 0
    assert "customerID" not in df.columns

def test_engineered_features():
    row = add_features(pd.DataFrame([SAMPLE])).iloc[0]
    assert row["num_services"] == 1
    assert row["avg_monthly_spend"] == 70.5
    assert row["is_new_customer"] == 1

def test_unknown_category_does_not_crash():
    prep = build_preprocessor().fit(X)
    new = pd.DataFrame([{**SAMPLE, "PaymentMethod": "Crypto"}])
    assert prep.transform(new).shape[0] == 1