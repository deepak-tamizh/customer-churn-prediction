import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "data/raw/telco_churn.csv"

def clean(df):
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    return df.drop(columns=["customerID"], errors="ignore")

def load_split(path=DATA_PATH):
    df = clean(pd.read_csv(path))
    y = (df.pop("Churn") == "Yes").astype(int)
    # stratify keeps the same churn rate in train and test
    return train_test_split(df, y, test_size=0.2, stratify=y, random_state=42)