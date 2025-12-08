# preprocessing.py

import pandas as pd
import numpy as np

def load_data(path):
    """Load CSV from path or file-like."""
    df = pd.read_csv(path)
    return df

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.drop_duplicates()

    num_cols = df.select_dtypes(include=["int64", "float64"]).columns
    df[num_cols] = df[num_cols].fillna(-1)

    return df

def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "Time" in df.columns:
        df["Hour"] = (df["Time"] / 3600).astype(int) % 24
    if "Amount" in df.columns:
        df["LogAmount"] = np.log1p(df["Amount"])

    return df

def load_and_preprocess(path_or_buffer):
    df = load_data(path_or_buffer)
    df = clean_data(df)
    df = feature_engineering(df)
    return df
