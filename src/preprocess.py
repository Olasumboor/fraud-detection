import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
import os

RAW_PATH = "data/raw/creditcard.csv"
PROCESSED_DIR = "data/processed"


def load_and_scale(path: str = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    scaler = RobustScaler()
    df["Amount_scaled"] = scaler.fit_transform(df[["Amount"]])
    df["Time_scaled"] = scaler.fit_transform(df[["Time"]])
    df = df.drop(columns=["Amount", "Time"])
    return df


def split(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    X = df.drop(columns=["Class"])
    y = df["Class"]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


def save_splits(X_train, X_test, y_train, y_test, out_dir: str = PROCESSED_DIR):
    os.makedirs(out_dir, exist_ok=True)
    X_train.to_csv(f"{out_dir}/X_train.csv", index=False)
    X_test.to_csv(f"{out_dir}/X_test.csv", index=False)
    y_train.to_csv(f"{out_dir}/y_train.csv", index=False)
    y_test.to_csv(f"{out_dir}/y_test.csv", index=False)
    print(f"Saved splits to {out_dir}/")


if __name__ == "__main__":
    df = load_and_scale()
    X_train, X_test, y_train, y_test = split(df)
    save_splits(X_train, X_test, y_train, y_test)
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"Fraud in train: {y_train.sum()} ({y_train.mean()*100:.3f}%)")
    print(f"Fraud in test:  {y_test.sum()} ({y_test.mean()*100:.3f}%)")
