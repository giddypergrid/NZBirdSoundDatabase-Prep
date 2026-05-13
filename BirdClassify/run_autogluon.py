#!/usr/bin/env python3
"""
Bird Sound Classifier — AutoGluon Benchmark

Runs AutoGluon with a time budget to test many model types on BirdNET
1024-dim embeddings. Saves a detailed JSON report of every model tried
(name, hyperparameters, accuracy, F1, fit time) so you can pick the
best method and give it a full training run later.

Usage:
  python run.py                        # default 30 min, medium_quality
  python run.py --time 600             # 10 min quick scan
  python run.py --time 3600            # 1 hour thorough
  python run.py --presets best_quality  # try more model combos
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
REPORT_PATH   = SCRIPT_DIR / "benchmark_report.json"
BENCHMARK_DIR = SCRIPT_DIR / "_autogluon_tmp"
MODEL_DIR     = SCRIPT_DIR / "trained_model"

# ── Data defaults ──────────────────────────────────────────
EMBEDDING_DIM         = 1024
MIN_SAMPLES_PER_CLASS = 100
MAX_SAMPLES_PER_CLASS = 2500
TEST_SIZE             = 0.2
RANDOM_STATE          = 42

# ── Classes blocked due to consistently poor F1 (<0.40 across all models)
# These birds are acoustically ambiguous or have too few unique recordings
# to generalise — they drag down macro F1 and confuse nearby classes.
BLOCKED_CLASSES = {
    "x00458",   # 0.158 F1 — unknown/noisy class
    "tomtit1",  # 0.184 F1 — only ~15 source files despite 71k chunks
    "nezbel1",  # 0.293 F1 — acoustically ambiguous
    "oyster1",  # 0.313 F1 — too few recordings (112 samples)
    "eurbla",   # 0.362 F1 — acoustically ambiguous
    "ausbit1",  # 0.387 F1 — too few recordings (121 samples)
    "silver3",  # 0.397 F1 — acoustically ambiguous
    "nezfan1",  # 0.398 F1 — acoustically ambiguous
}


def log(msg=""):
    print(msg)
    sys.stdout.flush()


def get_model_hyperparams(predictor, model_name):
    try:
        info = predictor.info()
        hp = info.get("model_info", {}).get(model_name, {}).get("hyperparameters", {})
        if hp:
            clean = {}
            for k, v in hp.items():
                try:
                    json.dumps(v)
                    clean[k] = v
                except (TypeError, ValueError):
                    clean[k] = str(v)
            return clean
    except Exception:
        pass
    return {}


def evaluate_models(predictor, test_df, y_test, le):
    results = []
    lb = predictor.leaderboard(test_df, silent=True)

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
            pred_time = float(lb_row["pred_time_test"].values[0]) if len(lb_row) else None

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
                "pred_time_s":     round(pred_time, 3) if pred_time else None,
                "hyperparameters": get_model_hyperparams(predictor, mname),
                "per_class_f1":    per_class,
            }
            results.append(entry)

            log(f"\n  -- {mname} --")
            log(f"    Accuracy:    {acc:.4f}")
            log(f"    Macro F1:    {macro_f1:.4f}")
            log(f"    Weighted F1: {weighted_f1:.4f}")
            if fit_time:
                log(f"    Fit time:    {fmt_time(fit_time)}")

        except Exception as e:
            log(f"\n  -- {mname} -- FAILED: {e}")

    results.sort(key=lambda x: x["macro_f1"], reverse=True)
    return results


def save_report(results, total_elapsed, config):
    report = {
        "timestamp":     datetime.now().isoformat(timespec="seconds"),
        "config":        config,
        "total_time_s":  round(total_elapsed, 1),
        "models_tested": len(results),
        "best_model":    results[0]["model_name"] if results else None,
        "best_macro_f1": results[0]["macro_f1"] if results else None,
        "results":       results,
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    log(f"\n  Report saved: {REPORT_PATH}")


def main():
    parser = argparse.ArgumentParser(description="AutoGluon model benchmark")
    parser.add_argument("--presets", default="high_quality",
                        choices=["best_quality", "high_quality",
                                 "medium_quality", "good_quality"],
                        help="AutoGluon preset (default: high_quality)")
    args = parser.parse_args()

    presets = args.presets
    cpus    = 16
    gpus    = 1

    log("\n" + "=" * 62)
    log("  Bird Sound Classifier — AutoGluon Benchmark")
    log(f"  Python:  {sys.version}")
    log(f"  CPUs:    {cpus}  |  GPUs: {gpus}")
    log(f"  Preset:  {presets}")
    log(f"  Metric:  f1_macro  |  Time limit: none")
    log("=" * 62)

    if not DB_PATH.exists():
        log(f"  ERROR: {DB_PATH} not found.")
        return

    # ── Load & prepare ──
    X, y = load_data(DB_PATH, EMBEDDING_DIM)
    X, y = balance_data(X, y, MIN_SAMPLES_PER_CLASS, MAX_SAMPLES_PER_CLASS, RANDOM_STATE,
                        blocked=BLOCKED_CLASSES)
    train_df, test_df, le, scaler = prepare_dataframes(
        X, y, EMBEDDING_DIM, TEST_SIZE, RANDOM_STATE,
    )
    y_test = test_df["label"].values

    # ── Run AutoGluon ──
    log(f"\n  Starting — no time limit, all models will finish naturally ...")
    t0 = time.time()

    predictor = TabularPredictor(
        label="label",
        path=str(BENCHMARK_DIR),
        eval_metric="f1_macro",
        verbosity=2,
    ).fit(
        train_data=train_df,
        time_limit=21600,         # 6-hour hard cap
        presets=presets,
        num_cpus=cpus,
        num_gpus=gpus,            # NN_TORCH uses RTX 4000
        hyperparameters={"XGB": {}, "NN_TORCH": {}},
        hyperparameter_tune_kwargs=None,
        num_bag_folds=4,
        dynamic_stacking=False,
    )

    elapsed = time.time() - t0
    log(f"\n  Benchmark done in {fmt_time(elapsed)}")

    # ── Evaluate every model ──
    results = evaluate_models(predictor, test_df, y_test, le)

    # ── Summary table ──
    log("\n" + "=" * 62)
    log("  RANKING (by Macro F1)")
    log("=" * 62)
    log(f"  {'#':<4} {'Model':<35} {'F1':>8} {'Acc':>8} {'Time':>8}")
    log(f"  {'─'*4} {'─'*35} {'─'*8} {'─'*8} {'─'*8}")
    for i, r in enumerate(results, 1):
        ft = fmt_time(r["fit_time_s"]) if r["fit_time_s"] else "?"
        log(f"  {i:<4} {r['model_name']:<35} {r['macro_f1']:>8.4f} "
            f"{r['accuracy']:>8.4f} {ft:>8}")

    # ── Save report ──
    config = {
        "time_limit_s":          28800,
        "presets":               presets,
        "n_train":               int(train_df.shape[0]),
        "n_test":                int(test_df.shape[0]),
        "n_classes":             int(len(le.classes_)),
        "min_samples_per_class": MIN_SAMPLES_PER_CLASS,
        "max_samples_per_class": MAX_SAMPLES_PER_CLASS,
        "embedding_dim":         EMBEDDING_DIM,
        "blocked_classes":       sorted(BLOCKED_CLASSES),
    }
    save_report(results, elapsed, config)

    # ── Save trained model permanently before cleanup ──
    try:
        if MODEL_DIR.exists():
            shutil.rmtree(MODEL_DIR)
        shutil.copytree(BENCHMARK_DIR, MODEL_DIR)
        log(f"  Model saved to: {MODEL_DIR}")
    except Exception as e:
        log(f"  [ERROR] Could not save model: {e}")

    # ── Cleanup temp AutoGluon dir ──
    try:
        shutil.rmtree(BENCHMARK_DIR)
        log("  Cleaned up temp AutoGluon dir.")
    except Exception as e:
        log(f"  [WARN] Could not delete {BENCHMARK_DIR}: {e}")

    log("\n" + "=" * 62)
    if results:
        log(f"  Best: {results[0]['model_name']}  (Macro F1 = {results[0]['macro_f1']:.4f})")
    log(f"  Review {REPORT_PATH.name} for full details.")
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
