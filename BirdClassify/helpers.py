"""
Helper functions — data loading, balancing, DataFrame prep.
Keeps run.py focused on AutoGluon configuration only.
"""

import struct
import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


# ── Serialization ──────────────────────────────────────────
def deserialize_embedding(blob: bytes) -> np.ndarray:
    n = len(blob) // 4
    return np.array(struct.unpack(f"{n}f", blob), dtype=np.float32)


def fmt_time(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    m, s = divmod(int(seconds), 60)
    return f"{m}m {s}s"


# ── Data loading ───────────────────────────────────────────
def load_data(db_path: Path, embedding_dim: int = 1024):
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM bird_embeddings")
    total = cur.fetchone()[0]
    print(f"  Loading {total} rows from {db_path.name} ...")

    cur.execute("SELECT ebird_code, embedding FROM bird_embeddings")
    X_list, y_list = [], []
    for ebird_code, blob in cur:
        emb = deserialize_embedding(blob)
        if emb.shape[0] == embedding_dim:
            X_list.append(emb)
            y_list.append(ebird_code)
    conn.close()

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list)
    print(f"  Loaded {X.shape[0]} samples, {len(np.unique(y))} classes")
    return X, y


# ── Balancing ──────────────────────────────────────────────
def balance_data(X, y, min_samples: int, max_samples: int, random_state: int = 42,
                 blocked: set = None):
    unique, counts = np.unique(y, return_counts=True)
    keep_mask = np.isin(y, unique[counts >= min_samples])
    X, y = X[keep_mask], y[keep_mask]
    dropped = len(unique) - len(np.unique(y))
    if dropped:
        print(f"  Dropped {dropped} classes with < {min_samples} samples")

    if blocked:
        keep_mask = ~np.isin(y, list(blocked))
        X, y = X[keep_mask], y[keep_mask]
        print(f"  Blocked {len(blocked)} classes: {sorted(blocked)}")

    unique, counts = np.unique(y, return_counts=True)
    rng = np.random.default_rng(random_state)
    keep_idx = []
    for cls in unique:
        idx = np.where(y == cls)[0]
        if len(idx) > max_samples:
            idx = rng.choice(idx, max_samples, replace=False)
        keep_idx.extend(idx)
    X, y = X[np.array(keep_idx)], y[np.array(keep_idx)]
    print(f"  Balanced: {X.shape[0]} samples, {len(np.unique(y))} classes "
          f"(capped at {max_samples})")
    return X, y


# ── Prepare train/test DataFrames for AutoGluon ───────────
def prepare_dataframes(X, y, embedding_dim: int = 1024,
                       test_size: float = 0.2, random_state: int = 42):
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=test_size, random_state=random_state, stratify=y_enc,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print(f"  Train: {X_train.shape[0]}  |  Test: {X_test.shape[0]}  |  "
          f"Classes: {len(le.classes_)}")

    cols = [f"f{i}" for i in range(embedding_dim)]
    train_df = pd.DataFrame(X_train, columns=cols)
    train_df["label"] = y_train
    test_df = pd.DataFrame(X_test, columns=cols)
    test_df["label"] = y_test

    return train_df, test_df, le, scaler
