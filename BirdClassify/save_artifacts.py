"""
Regenerate scaler.pkl, label_encoder.pkl, class_mapping.json from embeddings.db.

Must use identical parameters to run_autogluon.py so the saved artifacts
match the model that was trained.
"""

import json
import pickle
import sys
from pathlib import Path

SCRIPT_DIR            = Path(__file__).resolve().parent
DB_PATH               = SCRIPT_DIR / "embeddings.db"
ARTIFACTS_DIR         = SCRIPT_DIR / "trained_model" / "artifacts"

EMBEDDING_DIM         = 1024
MIN_SAMPLES_PER_CLASS = 100
MAX_SAMPLES_PER_CLASS = 2500
TEST_SIZE             = 0.2
RANDOM_STATE          = 42

BLOCKED_CLASSES = {
    "x00458", "tomtit1", "nezbel1", "oyster1",
    "eurbla", "ausbit1", "silver3", "nezfan1",
}


def main():
    from helpers import load_data, balance_data, prepare_dataframes

    print(f"Loading data from {DB_PATH} ...")
    X, y = load_data(DB_PATH, EMBEDDING_DIM)
    X, y = balance_data(X, y, MIN_SAMPLES_PER_CLASS, MAX_SAMPLES_PER_CLASS,
                        RANDOM_STATE, blocked=BLOCKED_CLASSES)

    # prepare_dataframes fits le and scaler on the training split
    _, _, le, scaler = prepare_dataframes(X, y, EMBEDDING_DIM, TEST_SIZE, RANDOM_STATE)

    # {str(int_label): ebird_code} — matches how classifier.py reads predict_proba columns
    class_mapping = {str(i): cls for i, cls in enumerate(le.classes_)}

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(ARTIFACTS_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(ARTIFACTS_DIR / "label_encoder.pkl", "wb") as f:
        pickle.dump(le, f)
    with open(ARTIFACTS_DIR / "class_mapping.json", "w", encoding="utf-8") as f:
        json.dump(class_mapping, f, indent=2)

    print(f"\nSaved to {ARTIFACTS_DIR}:")
    print(f"  scaler.pkl         (StandardScaler, {EMBEDDING_DIM}-d)")
    print(f"  label_encoder.pkl  ({len(le.classes_)} classes)")
    print(f"  class_mapping.json ({len(class_mapping)} entries)")
    print("\nFirst 5 class mappings:")
    for k, v in list(class_mapping.items())[:5]:
        print(f"  {k} -> {v}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nERROR: {e}")
        sys.exit(1)
