#!/usr/bin/env python3
"""
Bird Sound Classifier — Final LightGBM Training

Trains a production-ready LightGBM model using AutoGluon's best_quality
preset (k-fold bagging + stacking). Saves the trained model, label
encoder, and scaler for later inference.

Usage:
  python train_lightgbm.py                  # default 1 hour
  python train_lightgbm.py --time 5400      # 1.5 hours
"""

import os
import sys
import json
import time
import pickle
import argparse
import traceback
from pathlib import Path
from datetime import datetime

import numpy as np
from sklearn.metrics import classification_report, accuracy_score
from autogluon.tabular import TabularPredictor

from helpers import load_data, balance_data, prepare_dataframes, fmt_time

# ── Paths ──────────────────────────────────────────────────
SCRIPT_DIR    = Path(__file__).resolve().parent
DB_PATH       = SCRIPT_DIR / "embeddings.db"
MODEL_DIR     = SCRIPT_DIR / "trained_model"
REPORT_PATH   = SCRIPT_DIR / "training_report.json"

# ── Data defaults ──────────────────────────────────────────
EMBEDDING_DIM         = 1024
MIN_SAMPLES_PER_CLASS = 100
MAX_SAMPLES_PER_CLASS = 2000
TEST_SIZE             = 0.2
RANDOM_STATE          = 42


def log(msg=""):
    print(msg)
    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description="Train final LightGBM model")
    parser.add_argument("--time", type=int, default=3600,
                        help="Time budget in seconds (default 3600 = 1 hour)")
    args = parser.parse_args()

    time_limit = args.time
    cpus       = os.cpu_count()

    log("\n" + "=" * 62)
    log("  Bird Sound Classifier — Final LightGBM Training")
    log(f"  Python:  {sys.version}")
    log(f"  CPUs:    {cpus}")
    log(f"  Budget:  {time_limit}s ({time_limit // 60} min)")
    log(f"  Preset:  best_quality (bagging + stacking)")
    log(f"  Metric:  f1_macro")
    log(f"  Output:  {MODEL_DIR}")
    log("=" * 62)

    if not DB_PATH.exists():
        log(f"  ERROR: {DB_PATH} not found.")
        return

    # ── Load & prepare ──
    X, y = load_data(DB_PATH, EMBEDDING_DIM)
    X, y = balance_data(X, y, MIN_SAMPLES_PER_CLASS, MAX_SAMPLES_PER_CLASS, RANDOM_STATE)
    train_df, test_df, le, scaler = prepare_dataframes(
        X, y, EMBEDDING_DIM, TEST_SIZE, RANDOM_STATE,
    )
    y_test = test_df["label"].values

    # ── Train ──
    log(f"\n  Training LightGBM with best_quality (max {time_limit}s) ...")
    log(f"  AutoGluon handles bagging, stacking, and hyperparameters\n")
    t0 = time.time()

    predictor = TabularPredictor(
        label="label",
        path=str(MODEL_DIR),
        eval_metric="f1_macro",
        verbosity=2,
    ).fit(
        train_data=train_df,
        time_limit=time_limit,
        presets="best_quality",
        hyperparameters={"GBM": {}},
        dynamic_stacking=False,
        num_stack_levels=1,
        num_cpus=cpus,
    )

    elapsed = time.time() - t0
    log(f"\n  Training done in {fmt_time(elapsed)}")

    # ── Evaluate on held-out test set ──
    log("\n  Evaluating on test set ...")
    best_model = predictor.model_best
    y_pred = predictor.predict(test_df.drop(columns=["label"])).values
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, target_names=le.classes_,
        output_dict=True, zero_division=0,
    )
    macro_f1    = report["macro avg"]["f1-score"]
    weighted_f1 = report["weighted avg"]["f1-score"]

    per_class = {
        cls: round(report[cls]["f1-score"], 4)
        for cls in le.classes_ if cls in report
    }

    log(f"\n  -- Best Model: {best_model} --")
    log(f"    Accuracy:    {acc:.4f}")
    log(f"    Macro F1:    {macro_f1:.4f}")
    log(f"    Weighted F1: {weighted_f1:.4f}")
    log(f"    Fit time:    {fmt_time(elapsed)}")

    # ── Save label encoder & scaler for inference ──
    artifacts_dir = MODEL_DIR / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)

    with open(artifacts_dir / "label_encoder.pkl", "wb") as f:
        pickle.dump(le, f)
    with open(artifacts_dir / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    # Save class mapping as readable JSON
    class_map = {int(i): name for i, name in enumerate(le.classes_)}
    with open(artifacts_dir / "class_mapping.json", "w") as f:
        json.dump(class_map, f, indent=2)

    log(f"\n  Saved artifacts to {artifacts_dir}/")
    log(f"    - label_encoder.pkl  (decode predictions → bird names)")
    log(f"    - scaler.pkl         (StandardScaler for embeddings)")
    log(f"    - class_mapping.json ({len(class_map)} classes)")

    # ── Save training report ──
    training_report = {
        "timestamp":    datetime.now().isoformat(timespec="seconds"),
        "config": {
            "time_limit_s":         time_limit,
            "presets":              "best_quality",
            "n_train":              int(train_df.shape[0]),
            "n_test":               int(test_df.shape[0]),
            "n_classes":            int(len(le.classes_)),
            "min_samples_per_class": MIN_SAMPLES_PER_CLASS,
            "max_samples_per_class": MAX_SAMPLES_PER_CLASS,
        },
        "total_time_s":  round(elapsed, 1),
        "best_model":    best_model,
        "accuracy":      round(acc, 4),
        "macro_f1":      round(macro_f1, 4),
        "weighted_f1":   round(weighted_f1, 4),
        "per_class_f1":  per_class,
        "model_path":    str(MODEL_DIR),
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(training_report, f, indent=2, ensure_ascii=False)
    log(f"  Report saved: {REPORT_PATH}")

    log("\n" + "=" * 62)
    log(f"  DONE — {best_model}  (Macro F1 = {macro_f1:.4f})")
    log(f"  Model saved at: {MODEL_DIR}")
    log(f"  To load later:")
    log(f'    predictor = TabularPredictor.load("{MODEL_DIR}")')
    log("=" * 62 + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\n" + "!" * 62)
        print("  FATAL ERROR:")
        print("!" * 62)
        traceback.print_exc()
        sys.stdout.flush()
        sys.exit(1)
