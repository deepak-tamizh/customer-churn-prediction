from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SERVICES = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
BASE_NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
NEW_NUMERIC = ["num_services", "avg_monthly_spend", "is_new_customer"]

def add_features(df):
    df = df.copy()
    df["num_services"] = (df[SERVICES] == "Yes").sum(axis=1)
    df["avg_monthly_spend"] = df["TotalCharges"] / df["tenure"].clip(lower=1)
    df["is_new_customer"] = (df["tenure"] <= 12).astype(int)
    return df

def build_preprocessor(engineer=True):
    numeric = BASE_NUMERIC + (NEW_NUMERIC if engineer else [])
    encode = ColumnTransformer(
        [("num", StandardScaler(), numeric)],          # scale numbers
        remainder=OneHotEncoder(handle_unknown="ignore"),  # encode text
    )
    steps = [("features", FunctionTransformer(add_features))] if engineer else []
    return Pipeline(steps + [("encode", encode)])