"""Loading, cleaning (corpus preparation) and feature engineering.

Every function here is row-wise and fits nothing from the data, so applying
it BEFORE the train/test split cannot leak information. Anything that learns
from data (imputation statistics, scaling, encoding) lives in the sklearn
Pipeline in modelling.py and is fitted on training folds only.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import RAW_CSV, SEED, TEST_SIZE

ADDON_SERVICES = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                  "TechSupport", "StreamingTV", "StreamingMovies"]
YES_NO_COLS = ["Partner", "Dependents", "PhoneService", "MultipleLines",
               "PaperlessBilling", *ADDON_SERVICES]
SENSITIVE = ["gender", "SeniorCitizen"]  # audited in the ethics notebook
TARGET = "Churn"


def load_raw(path=RAW_CSV) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Corpus preparation. Each step is justified in notebook 01."""
    df = df.copy()
    df = df.drop(columns="customerID")                      # identifier, no signal
    # TotalCharges: stored as text; 11 blank strings all belong to tenure == 0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)     # not billed yet -> 0
    # 'No internet service' / 'No phone service' duplicate InternetService/PhoneService
    df = df.replace({"No internet service": "No", "No phone service": "No"})
    for c in YES_NO_COLS:                                   # consistent 0/1 encoding
        df[c] = (df[c] == "Yes").astype(int)
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineered features (justified by EDA findings, see notebook 01)."""
    df = df.copy()
    df["num_services"] = df[ADDON_SERVICES].sum(axis=1)
    df["tenure_group"] = pd.cut(df["tenure"], [-1, 12, 24, 48, 72],
                                labels=["0-12m", "13-24m", "25-48m", "49-72m"]).astype(str)
    df["charges_per_service"] = df["MonthlyCharges"] / (df["num_services"] + 1)
    df["auto_pay"] = df["PaymentMethod"].str.contains("automatic").astype(int)
    hist_avg = np.where(df["tenure"] > 0, df["TotalCharges"] / df["tenure"].replace(0, 1),
                        df["MonthlyCharges"])
    df["charge_change"] = df["MonthlyCharges"] - hist_avg   # >0: paying more than historically
    return df


# ---- column groups for the two experimental settings -----------------------
NUM_BASE = ["tenure", "MonthlyCharges", "TotalCharges"]
BIN_BASE = ["SeniorCitizen", *YES_NO_COLS]
CAT_BASE = ["InternetService", "Contract", "PaymentMethod"]

NUM_ENG = NUM_BASE + ["num_services", "charges_per_service", "charge_change"]
BIN_ENG = BIN_BASE + ["auto_pay"]
CAT_ENG = CAT_BASE + ["tenure_group"]

FEATURE_SETS = {
    "base": (NUM_BASE, BIN_BASE, CAT_BASE),          # Setting 1
    "engineered": (NUM_ENG, BIN_ENG, CAT_ENG),       # Setting 2
}


def get_split(df: pd.DataFrame):
    """Single stratified 80/20 split used by every experiment."""
    return train_test_split(df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=SEED)