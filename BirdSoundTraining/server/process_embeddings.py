#!/usr/bin/env python3
"""
Bird Audio Embedding Processor — Server Edition
Processes bird audio files → 1024-dim BirdNET embeddings → SQLite database.

Key differences from local version:
  - SQLite instead of MySQL (single .db file, easy to download)
  - Multiprocessing (4 workers) to saturate all vCPUs
  - Config loaded from config.env
  - Linux-native paths
"""

import os
import sys
import io
import csv
import struct
import time
import sqlite3
import multiprocessing as mp
from pathlib import Path
from typing import Optional, List
from contextlib import contextmanager
from functools import partial

# ── Suppress noisy libraries BEFORE any TF/birdnet import ──
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import warnings
warnings.filterwarnings("ignore")

import logging
logging.disable(logging.CRITICAL)

import numpy as np


# ─────────────────────────────────────────────────────────────
# Config loader
# ─────────────────────────────────────────────────────────────
def load_config(env_path: str = "config.env") -> dict:
    """Parse key=value lines from config.env (ignores comments & blanks)."""
    cfg = {}
    with open(env_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            key, _, val = line.partition("=")
            cfg[key.strip()] = val.strip()
    return cfg

CFG = load_config()

WORKSPACE      = Path(__file__).resolve().parent
CSV_PATH       = str(WORKSPACE / CFG["CSV_PATH"])
AUDIO_DIR      = str(WORKSPACE / CFG["AUDIO_DIR"])
DB_PATH        = str(WORKSPACE / CFG["DB_PATH"])
NUM_WORKERS    = int(CFG.get("NUM_WORKERS", "4"))
TFLITE_THREADS = int(CFG.get("TFLITE_THREADS", "1"))
BATCH_COMMIT   = int(CFG.get("BATCH_COMMIT", "100"))
EMBEDDING_DIM  = int(CFG.get("EMBEDDING_DIM", "1024"))
MAX_ERRORS     = int(CFG.get("MAX_ERRORS_SHOWN", "30"))


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────
def fmt_time(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        m, s = divmod(int(seconds), 60)
        return f"{m}m {s}s"
    h, rem = divmod(int(seconds), 3600)
    return f"{h}h {rem // 60}m"


def serialize_embedding(embedding: List[float]) -> bytes:
    return struct.pack(f"{len(embedding)}f", *embedding)


@contextmanager
def silent():
    real_out, real_err = sys.stdout, sys.stderr
    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()
    try:
        yield
    finally:
        sys.stdout = real_out
        sys.stderr = real_err


# ─────────────────────────────────────────────────────────────
# Progress (runs in main process, reads from result queue)
# ─────────────────────────────────────────────────────────────
class Progress:
    def __init__(self, total: int):
        self.total = total
        self.ok = 0
        self.skip = 0
        self.miss = 0
        self.err = 0
        self.start = time.time()
        self._last = 0.0
        self.errors: List[str] = []

    @property
    def done(self) -> int:
        return self.ok + self.skip + self.miss + self.err

    def update(self, status: str, msg: str = ""):
        if status == "ok":
            self.ok += 1
        elif status == "skip":
            self.skip += 1
        elif status == "miss":
            self.miss += 1
            if len(self.errors) < MAX_ERRORS:
                self.errors.append(msg)
        elif status == "err":
            self.err += 1
            if len(self.errors) < MAX_ERRORS:
                self.errors.append(msg)
        self._draw()

    def _draw(self, force: bool = False):
        now = time.time()
        if not force and (now - self._last) < 0.5:
            return
        self._last = now
        elapsed = now - self.start
        done = self.done
        pct = (done / self.total * 100) if self.total else 0

        if elapsed > 0 and 0 < done < self.total:
            eta = fmt_time((self.total - done) / (done / elapsed))
        elif done >= self.total:
            eta = "done"
        else:
            eta = "..."

        speed = f"{done / elapsed:.1f}/s" if elapsed > 0.1 else "---"
        w = 30
        filled = int(w * done / self.total) if self.total else 0
        bar = "█" * filled + "░" * (w - filled)

        sys.stdout.write(
            f"\r  {bar}  {pct:5.1f}%  "
            f"ok:{self.ok}  skip:{self.skip}  "
            f"miss:{self.miss}  err:{self.err}  "
            f"[{speed}  ETA {eta}]   "
        )
        sys.stdout.flush()

    def finish(self):
        self._draw(force=True)
        elapsed = time.time() - self.start
        print("\n")
        print("=" * 62)
        print("  COMPLETED")
        print("=" * 62)
        print(f"  Total rows in CSV : {self.total}")
        print(f"  Embedded (new)    : {self.ok}")
        print(f"  Skipped (exist)   : {self.skip}")
        print(f"  File not found    : {self.miss}")
        print(f"  Errors            : {self.err}")
        print(f"  Wall time         : {fmt_time(elapsed)}")
        if self.total > 0 and elapsed > 0:
            print(f"  Throughput        : {self.done / elapsed:.1f} files/s")
        print("=" * 62)
        if self.errors:
            print(f"\n  First {len(self.errors)} error details:")
            for i, e in enumerate(self.errors, 1):
                print(f"    {i:3d}. {e}")
        print()


# ─────────────────────────────────────────────────────────────
# SQLite database
# ─────────────────────────────────────────────────────────────
def init_db(db_path: str):
    """Create the SQLite database and table if needed."""
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS bird_embeddings (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            filename  TEXT    NOT NULL UNIQUE,
            ebird_code TEXT   NOT NULL,
            embedding BLOB   NOT NULL,
            created_at TEXT   DEFAULT (datetime('now'))
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_filename ON bird_embeddings(filename)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_ebird ON bird_embeddings(ebird_code)")
    conn.commit()
    conn.close()


def load_existing(db_path: str) -> set:
    conn = sqlite3.connect(db_path)
    rows = conn.execute("SELECT filename FROM bird_embeddings").fetchall()
    conn.close()
    return {r[0] for r in rows}


# ─────────────────────────────────────────────────────────────
# Worker process
# ─────────────────────────────────────────────────────────────
# Each worker has its OWN TFLite interpreter + birdnetlib Analyzer
# (one per vCPU — fully parallel, no GIL issues).

AUDIO_EXTENSIONS = (".flac", ".wav", ".mp3", ".ogg", ".m4a")


def find_audio(filename: str, ebird_code: str) -> Optional[str]:
    base = Path(AUDIO_DIR) / ebird_code
    direct = base / filename
    if direct.exists():
        return str(direct)
    stem = Path(filename).stem
    for ext in AUDIO_EXTENSIONS:
        p = base / (stem + ext)
        if p.exists():
            return str(p)
    return None


def worker_init():
    """Called once per worker process to load the model."""
    global _analyzer, _interp, _input_idx, _emb_idx

    with silent():
        from birdnetlib.analyzer import Analyzer
        _analyzer = Analyzer()

    import tensorflow.lite as tflite
    _interp = tflite.Interpreter(
        model_path=_analyzer.model_path,
        num_threads=TFLITE_THREADS,
        experimental_preserve_all_tensors=True,
    )
    _interp.allocate_tensors()
    _input_idx = _analyzer.input_layer_index
    _emb_idx = _analyzer.output_layer_index - 1


def worker_process(item):
    """Process one (filename, ebird_code) tuple. Returns (status, msg)."""
    filename, ebird_code = item

    audio_path = find_audio(filename, ebird_code)
    if audio_path is None:
        return ("miss", f"{filename} — not found in {ebird_code}/")

    try:
        from birdnetlib import Recording
        with silent():
            rec = Recording(_analyzer, audio_path)
            rec.read_audio_data()

        chunks = getattr(rec, "chunks", None)
        if not chunks or len(chunks) == 0:
            return ("err", f"{filename} — no audio chunks")

        vectors = []
        for chunk in chunks:
            data = np.array([chunk], dtype="float32")
            _interp.resize_tensor_input(_input_idx, list(data.shape))
            _interp.allocate_tensors()
            _interp.set_tensor(_input_idx, data)
            _interp.invoke()
            vectors.append(_interp.get_tensor(_emb_idx)[0])

        avg = np.mean(vectors, axis=0)
        if avg.shape[0] != EMBEDDING_DIM:
            return ("err", f"{filename} — wrong dim {avg.shape[0]}")

        blob = serialize_embedding(avg.tolist())
        return ("ok", filename, ebird_code, blob)

    except Exception as e:
        return ("err", f"{filename} — {str(e)[:120]}")


# ─────────────────────────────────────────────────────────────
# CSV loader
# ─────────────────────────────────────────────────────────────
def load_csv(path: str):
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fn = row.get("filename", "").strip()
            ec = row.get("eBird", "").strip()
            if fn and ec:
                yield fn, ec


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
def main():
    print()
    print("=" * 62)
    print("  Bird Audio Embedding Processor — Server")
    print("=" * 62)

    # ── Step 1: CSV ──
    print("\n  [1/5] Reading CSV ...")
    rows = list(load_csv(CSV_PATH))
    total = len(rows)
    print(f"         {total} files listed.")

    # ── Step 2: Database ──
    print("\n  [2/5] Initializing SQLite ...")
    init_db(DB_PATH)
    existing = load_existing(DB_PATH)
    print(f"         {len(existing)} embeddings already in DB.")

    # ── Step 3: Filter work ──
    print("\n  [3/5] Filtering already-done files ...")
    todo = [(fn, ec) for fn, ec in rows if fn not in existing]
    skip_count = total - len(todo)
    print(f"         {skip_count} skipped, {len(todo)} to process.")

    # ── Step 4: Spawn workers ──
    print(f"\n  [4/5] Spawning {NUM_WORKERS} worker processes ...")
    print(f"         TFLite threads per worker: {TFLITE_THREADS}")
    print(f"         Batch commit size: {BATCH_COMMIT}")

    # ── Step 5: Process ──
    print(f"\n  [5/5] Processing ...\n")
    progress = Progress(total)
    progress.skip = skip_count  # pre-fill skipped count

    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    pending = 0

    try:
        with mp.Pool(processes=NUM_WORKERS, initializer=worker_init) as pool:
            for result in pool.imap_unordered(worker_process, todo, chunksize=4):
                status = result[0]

                if status == "ok":
                    _, filename, ebird_code, blob = result
                    conn.execute(
                        "INSERT OR REPLACE INTO bird_embeddings "
                        "(filename, ebird_code, embedding) VALUES (?, ?, ?)",
                        (filename, ebird_code, blob),
                    )
                    pending += 1
                    if pending >= BATCH_COMMIT:
                        conn.commit()
                        pending = 0
                    progress.update("ok")
                else:
                    progress.update(status, result[1] if len(result) > 1 else "")

    except KeyboardInterrupt:
        print("\n\n  Interrupted. Committing pending writes ...")

    if pending:
        conn.commit()
    conn.close()
    progress.finish()

    db_size = Path(DB_PATH).stat().st_size / (1024 * 1024)
    print(f"  Output: {DB_PATH} ({db_size:.1f} MB)")
    print(f"  To download:  scp <pod>:{WORKSPACE / CFG['DB_PATH']} .")
    print()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    try:
        main()
    except Exception as e:
        print(f"\n  FATAL: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
