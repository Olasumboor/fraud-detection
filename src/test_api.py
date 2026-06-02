"""Quick smoke test — run while the API server is up."""
import requests
import pandas as pd
import json

BASE = "http://localhost:8000"


def sample_transaction(df: pd.DataFrame, label: int) -> dict:
    row = df[df["Class"] == label].sample(1, random_state=42).iloc[0]
    return {c: float(row[c]) for c in row.index if c != "Class"}


def main():
    df = pd.read_csv("data/processed/X_test.csv")
    y  = pd.read_csv("data/processed/y_test.csv").squeeze()
    df["Class"] = y.values

    print("=== /health ===")
    r = requests.get(f"{BASE}/health")
    print(json.dumps(r.json(), indent=2))

    print("\n=== /predict (legit transaction) ===")
    legit_tx = sample_transaction(df, label=0)
    r = requests.post(f"{BASE}/predict", json=legit_tx)
    print(json.dumps(r.json(), indent=2))

    print("\n=== /predict (fraud transaction) ===")
    fraud_tx = sample_transaction(df, label=1)
    r = requests.post(f"{BASE}/predict", json=fraud_tx)
    print(json.dumps(r.json(), indent=2))

    print("\n=== /predict/batch (5 mixed transactions) ===")
    batch = [sample_transaction(df, label=i % 2) for i in range(5)]
    r = requests.post(f"{BASE}/predict/batch", json=batch)
    for i, pred in enumerate(r.json()):
        print(f"  tx[{i}] fraud_prob={pred['fraud_probability']:.4f}  is_fraud={pred['is_fraud']}")


if __name__ == "__main__":
    main()
