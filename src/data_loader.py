# src/data_loader.py

from preprocessing import load_data, preprocess_pipeline


def load_and_preprocess(file_path: str):
    """Loads CSV from path and applies full preprocessing."""
    df = load_data(file_path)
    df = preprocess_pipeline(df)
    return df
