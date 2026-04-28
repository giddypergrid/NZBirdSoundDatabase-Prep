#!/usr/bin/env python3
"""
Bird Sound Classifier — Focused LightGBMXT Testing

Tests multiple LightGBM hyperparameter configurations to find the
optimal setup. Uses AutoGluon with only LightGBM models, bagging,
and tuned parameters. Results appended to test_results.json.

Usage:
  python test_lightgbm.py                  # default 1 hour
  python test_lightgbm.py --time 7200      # 2 hours (more thorough)
  python test_lightgbm.py --time 10800     # 3 hours (best results)
"""

import os
import sys
import json
import time
import shutil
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
RESULTS_PATH  = SCRIPT_DIR / "test_results.json"
MODEL_DIR     = SCRIPT_DIR / "_lightgbm_tmp"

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
    parser = argparse.ArgumentParser(description="Focused LightGBMXT testing")
    parser.add_argument("--time", type=int, default=3600,
                        help="Time budget in seconds (default 3600 = 1 hour)")
    parser.add_argument("--presets", default="best_quality",
                        choices=["best_quality", "high_quality", "medium_quality"],
                        help="AutoGluon preset (default: best_quality for bagging)")
    args = parser.parse_args()

    time_limit = args.time
    presets    = args.presets
    cpus       = os.cpu_count()

    log("\n" + "=" * 62)
    log("  Bird Sound Classifier — LightGBMXT Focused Test")
    log(f"  Python:  {sys.version}")
    log(f"  CPUs:    {cpus}")
    log(f"  Budget:  {time_limit}s ({time_limit // 60} min)")
    log(f"  Preset:  {presets}")
    log(f"  Metric:  f1_macro")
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

    # ── Train (LightGBM only, let AutoGluon find best params) ──
    log(f"\n  Starting LightGBM test (max {time_limit}s) ...")
    log(f"  AutoGluon will auto-tune LightGBM hyperparameters")
    log(f"  Preset: {presets} (adds k-fold bagging for ~3-5% F1 boost)\n")
    t0 = time.time()

    predictor = TabularPredictor(
        label="label",
        path=str(MODEL_DIR),
        eval_metric="f1_macro",
        verbosity=2,
    ).fit(
        train_data=train_df,
        time_limit=time_limit,
        presets=presets,
        hyperparameters={"GBM": {}},
        hyperparameter_tune_kwargs="auto",
        num_cpus=cpus,
    )

    elapsed = time.time() - t0
    log(f"\n  Testing done in {fmt_time(elapsed)}")

    # ── Evaluate ──
    lb = predictor.leaderboard(test_df, silent=True)
    results = []

    for mname in predictor.model_names():
        try:
            y_pred = predictor.predict(test_df.drop(columns=["label"]), model=mname).values
            acc = accuracy_score(y_test, y_pred)
            report = classification_report(
                y_test, y_pred, target_names=le.classes_,
                output_dict=True, zero_division=0,
            )
            macro_f1    = report["macro avg"]["f1-score"]
            weighted_f1 = report["weighted avg"]["f1-score"]

            lb_row    = lb[lb["model"] == mname]
            fit_time  = float(lb_row["fit_time"].values[0]) if len(lb_row) else None

            # Get hyperparams from predictor info
            hp = {}
            try:
                info = predictor.info()
                hp = info.get("model_info", {}).get(mname, {}).get("hyperparameters", {})
                hp = {k: v for k, v in hp.items() if k not in ("ag_args",)}
                # Make JSON-safe
                safe_hp = {}
                for k, v in hp.items():
                    try:
                        json.dumps(v)
                        safe_hp[k] = v
                    except (TypeError, ValueError):
                        safe_hp[k] = str(v)
                hp = safe_hp
            except Exception:
                pass

            per_class = {
                cls: round(report[cls]["f1-score"], 4)
                for cls in le.classes_ if cls in report
            }

            entry = {
                "model_name":      mname,
                "accuracy":        round(acc, 4),
                "macro_f1":        round(macro_f1, 4),
                "weighted_f1":     round(weighted_f1, 4),
                "fit_time_s":      round(fit_time, 1) if fit_time else None,
                "hyperparameters": hp,
                "per_class_f1":    per_class,
            }
            results.append(entry)

            log(f"\n  -- {mname} --")
            log(f"    Accuracy:    {acc:.4f}")
            log(f"    Macro F1:    {macro_f1:.4f}")
            log(f"    Weighted F1: {weighted_f1:.4f}")
            if fit_time:
                log(f"    Fit time:    {fmt_time(fit_time)}")
            if hp:
                log(f"    Params:      {json.dumps(hp)}")

        except Exception as e:
            log(f"\n  -- {mname} -- FAILED: {e}")

    results.sort(key=lambda x: x["macro_f1"], reverse=True)

    # ── Summary ──
    log("\n" + "=" * 62)
    log("  RANKING (by Macro F1)")
    log("=" * 62)
    log(f"  {'#':<4} {'Model':<35} {'F1':>8} {'Acc':>8} {'Time':>8}")
    log(f"  {'─'*4} {'─'*35} {'─'*8} {'─'*8} {'─'*8}")
    for i, r in enumerate(results, 1):
        ft = fmt_time(r["fit_time_s"]) if r["fit_time_s"] else "?"
        log(f"  {i:<4} {r['model_name']:<35} {r['macro_f1']:>8.4f} "
            f"{r['accuracy']:>8.4f} {ft:>8}")

    # ── Save results ──
    full_report = {
        "timestamp":     datetime.now().isoformat(timespec="seconds"),
        "config": {
            "time_limit_s":         time_limit,
            "presets":              presets,
            "n_train":              int(train_df.shape[0]),
            "n_test":               int(test_df.shape[0]),
            "n_classes":            int(len(le.classes_)),
            "min_samples_per_class": MIN_SAMPLES_PER_CLASS,
            "max_samples_per_class": MAX_SAMPLES_PER_CLASS,
        },
        "total_time_s":  round(elapsed, 1),
        "models_tested": len(results),
        "best_model":    results[0]["model_name"] if results else None,
        "best_macro_f1": results[0]["macro_f1"] if results else None,
        "results":       results,
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, ensure_ascii=False)
    log(f"\n  Results saved: {RESULTS_PATH}")

    # ── Cleanup ──
    try:
        shutil.rmtree(MODEL_DIR)
        log("  Cleaned up temp dir.")
    except Exception as e:
        log(f"  [WARN] Could not delete {MODEL_DIR}: {e}")

    log("\n" + "=" * 62)
    if results:
        log(f"  Best: {results[0]['model_name']}  (Macro F1 = {results[0]['macro_f1']:.4f})")
        if results[0].get("hyperparameters"):
            log(f"  Params: {json.dumps(results[0]['hyperparameters'])}")
    log(f"  Review {RESULTS_PATH.name} for full details.")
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
