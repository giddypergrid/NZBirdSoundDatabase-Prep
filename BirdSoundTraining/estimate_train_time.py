#!/usr/bin/env python3
"""
Quick time estimate for XGBoost and LightGBM training.
Loads a small subset of embeddings, trains on 1000 samples, extrapolates.
"""

import struct
import sqlite3
import time
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

SCRIPT_DIR = Path(__file__).resolve().parent
DB_PATH = SCRIPT_DIR / "embeddings.db"
SAMPLE_SIZE = 200

def deserialize_embedding(blob: bytes) -> np.ndarray:
    n = len(blob) // 4
    return np.array(struct.unpack(f"{n}f", blob), dtype=np.float32)


def load_subset(n=SAMPLE_SIZE):
    conn = sqlite3.connect(str(DB_PATH))
    cur = conn.cursor()
    cur.execute(f"SELECT ebird_code, embedding FROM bird_embeddings ORDER BY RANDOM() LIMIT {n}")
    X, y = [], []
    for code, blob in cur:
        emb = deserialize_embedding(blob)
        if emb.shape[0] == 1024:
            X.append(emb)
            y.append(code)
    conn.close()
    return np.array(X, dtype=np.float32), np.array(y)


def estimate():
    print(f"  Loading {SAMPLE_SIZE} random samples ...")
    X, y = load_subset()

    # Keep only classes with >= 2 samples (needed for fit)
    unique, counts = np.unique(y, return_counts=True)
    keep = set(unique[counts >= 2])
    mask = np.isin(y, list(keep))
    X, y = X[mask], y[mask]

    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    n_classes = len(le.classes_)

    print(f"  Subset: {X.shape[0]} samples, {n_classes} classes\n")

    full_n = 22000

    models = {
        "XGBoost": XGBClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
            random_state=42, n_jobs=-1, tree_method="hist", verbosity=0,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=500, num_leaves=63, max_depth=-1,
            learning_rate=0.05, min_child_samples=10, subsample=0.8,
            colsample_bytree=0.8, class_weight="balanced",
            random_state=42, n_jobs=-1, verbose=-1,
        ),
    }

    for name, model in models.items():
        print(f"  [{name}] Training on {X.shape[0]} samples ...")
        t0 = time.time()
        model.fit(X, y_enc)
        elapsed = time.time() - t0
        ratio = full_n / X.shape[0]
        est = elapsed * ratio
        print(f"  [{name}] Subset time: {elapsed:.1f}s")
        print(f"  [{name}] Estimated full ({full_n} samples): ~{est:.0f}s ({est/60:.1f} min)\n")


if __name__ == "__main__":
    print()
    print("=" * 50)
    print("  Training Time Estimate")
    print("=" * 50)
    estimate()
