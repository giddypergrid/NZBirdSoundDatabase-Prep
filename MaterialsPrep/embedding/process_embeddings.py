#!/usr/bin/env python3
"""
Bird Audio Embedding Processor (MaterialsPrep/embedding)

Reads  ../bird_audio.csv  (filename, eBird)
       ../train_audio/<eBird>/<filename>
Writes ./embeddings.db    (SQLite, table bird_embeddings)

Audio pipeline per file:
  1. Load with librosa at 48 kHz (mono).
  2. If duration > MIN_TRIM_DURATION: strip first/last TRIM_SECONDS of noise.
  3. Chunk into 3 s windows; skip any short tail chunk.
  4. Run each chunk through BirdNET TFLite → 1024-dim embedding.
  5. Mean across chunks → one vector stored per file.

Runs on Windows and Linux. Uses multiprocessing when NUM_WORKERS > 1.
TFLite interpreter created with experimental_preserve_all_tensors=True so
the intermediate embedding tensor survives invoke() on Windows/XNNPACK.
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

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import warnings
warnings.filterwarnings("ignore")

import logging
logging.disable(logging.CRITICAL)

import numpy as np


# ─────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────
WORKSPACE = Path(__file__).resolve().parent


def load_config(env_path: Path) -> dict:
    cfg = {}
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            key, _, val = line.partition("=")
            cfg[key.strip()] = val.strip()
    return cfg


CFG = load_config(WORKSPACE / "config.env")

CSV_PATH         = str((WORKSPACE / CFG["CSV_PATH"]).resolve())
AUDIO_DIR        = str((WORKSPACE / CFG["AUDIO_DIR"]).resolve())
DB_PATH          = str((WORKSPACE / CFG["DB_PATH"]).resolve())
NUM_WORKERS      = int(CFG.get("NUM_WORKERS", "1"))
TFLITE_THREADS   = int(CFG.get("TFLITE_THREADS", "2"))
BATCH_COMMIT     = int(CFG.get("BATCH_COMMIT", "100"))
EMBEDDING_DIM    = int(CFG.get("EMBEDDING_DIM", "1024"))
MAX_ERRORS       = int(CFG.get("MAX_ERRORS_SHOWN", "30"))
TRIM_SECONDS     = float(CFG.get("TRIM_SECONDS", "0.5"))
MIN_TRIM_DURATION = float(CFG.get("MIN_TRIM_DURATION", "3.0"))

SAMPLE_RATE   = 48_000          # BirdNET expects 48 kHz
CHUNK_SAMPLES = SAMPLE_RATE * 3  # 3-second windows = 144 000 samples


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
# Audio helpers
# ─────────────────────────────────────────────────────────────
def load_and_trim(audio_path: str) -> np.ndarray:
    """Load audio at 48 kHz; trim start/end noise if file is long enough."""
    import librosa
    audio, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    duration = len(audio) / SAMPLE_RATE
    if duration > MIN_TRIM_DURATION:
        trim_samples = int(TRIM_SECONDS * SAMPLE_RATE)
        audio = audio[trim_samples:-trim_samples]
    return audio


def chunk_audio(audio: np.ndarray) -> List[np.ndarray]:
    """Split into fixed 3 s windows. Pad short tail chunk with zeros."""
    chunks = []
    for start in range(0, len(audio), CHUNK_SAMPLES):
        chunk = audio[start : start + CHUNK_SAMPLES]
        if len(chunk) < CHUNK_SAMPLES:
            chunk = np.pad(chunk, (0, CHUNK_SAMPLES - len(chunk)))
        chunks.append(chunk)
    return chunks


# ─────────────────────────────────────────────────────────────
# Progress bar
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
        bar = "#" * filled + "-" * (w - filled)

        sys.stdout.write(
            f"\r  [{bar}] {pct:5.1f}%  "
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
# SQLite
# ─────────────────────────────────────────────────────────────
def init_db(db_path: str):
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS bird_embeddings (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            filename   TEXT    NOT NULL UNIQUE,
            ebird_code TEXT    NOT NULL,
            embedding  BLOB    NOT NULL,
            created_at TEXT    DEFAULT (datetime('now'))
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_filename ON bird_embeddings(filename)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_ebird    ON bird_embeddings(ebird_code)")
    conn.commit()
    conn.close()


def load_existing(db_path: str) -> set:
    conn = sqlite3.connect(db_path)
    rows = conn.execute("SELECT filename FROM bird_embeddings").fetchall()
    conn.close()
    return {r[0] for r in rows}


# ─────────────────────────────────────────────────────────────
# Worker
# ─────────────────────────────────────────────────────────────
AUDIO_EXTENSIONS = (".flac", ".wav", ".mp3", ".ogg", ".m4a")

_interp    = None
_input_idx = None
_emb_idx   = None


def find_audio(filename: str, ebird_code: str) -> Optional[str]:
    base   = Path(AUDIO_DIR) / ebird_code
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
    """Load BirdNET TFLite model once per worker. birdnetlib used only for model path."""
    global _interp, _input_idx, _emb_idx

    with silent():
        from birdnetlib.analyzer import Analyzer
        analyzer = Analyzer()

    import tensorflow.lite as tflite
    _interp = tflite.Interpreter(
        model_path=analyzer.model_path,
        num_threads=TFLITE_THREADS,
        experimental_preserve_all_tensors=True,
    )
    _interp.allocate_tensors()
    _input_idx = analyzer.input_layer_index
    _emb_idx   = analyzer.output_layer_index - 1


def worker_process(item):
    filename, ebird_code = item

    audio_path = find_audio(filename, ebird_code)
    if audio_path is None:
        return ("miss", f"{filename} — not found in {ebird_code}/")

    try:
        audio  = load_and_trim(audio_path)
        chunks = chunk_audio(audio)
        if not chunks:
            return ("err", f"{filename} — no valid 3 s chunks after trimming")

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
            fn = (row.get("filename") or "").strip()
            ec = (row.get("eBird") or "").strip()
            if fn and ec:
                yield fn, ec


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
def main():
    print()
    print("=" * 62)
    print("  Bird Audio Embedding Processor — MaterialsPrep")
    print("=" * 62)
    print(f"  CSV    : {CSV_PATH}")
    print(f"  Audio  : {AUDIO_DIR}")
    print(f"  DB     : {DB_PATH}")
    print(f"  Workers: {NUM_WORKERS}  (TFLite threads/worker: {TFLITE_THREADS})")
    print(f"  Trim   : {TRIM_SECONDS}s each end if duration > {MIN_TRIM_DURATION}s")

    if not Path(CSV_PATH).is_file():
        print(f"\n  ERROR: CSV not found at {CSV_PATH}")
        sys.exit(1)
    if not Path(AUDIO_DIR).is_dir():
        print(f"\n  ERROR: audio dir not found at {AUDIO_DIR}")
        sys.exit(1)

    print("\n  [1/5] Reading CSV ...")
    rows  = list(load_csv(CSV_PATH))
    total = len(rows)
    print(f"         {total} files listed.")

    print("\n  [2/5] Initializing SQLite ...")
    init_db(DB_PATH)
    existing = load_existing(DB_PATH)
    print(f"         {len(existing)} embeddings already in DB.")

    print("\n  [3/5] Filtering already-done files ...")
    todo        = [(fn, ec) for fn, ec in rows if fn not in existing]
    skip_count  = total - len(todo)
    print(f"         {skip_count} skipped, {len(todo)} to process.")

    print(f"\n  [4/5] Preparing workers ...")
    print(f"         NUM_WORKERS={NUM_WORKERS}  BATCH_COMMIT={BATCH_COMMIT}")

    print(f"\n  [5/5] Processing ...\n")
    progress       = Progress(total)
    progress.skip  = skip_count

    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    pending = 0

    def handle(result):
        nonlocal pending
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

    try:
        if NUM_WORKERS <= 1:
            worker_init()
            for item in todo:
                handle(worker_process(item))
        else:
            with mp.Pool(processes=NUM_WORKERS, initializer=worker_init) as pool:
                for result in pool.imap_unordered(worker_process, todo, chunksize=4):
                    handle(result)
    except KeyboardInterrupt:
        print("\n\n  Interrupted. Committing pending writes ...")

    if pending:
        conn.commit()
    conn.close()
    progress.finish()

    if Path(DB_PATH).exists():
        db_size = Path(DB_PATH).stat().st_size / (1024 * 1024)
        print(f"  Output: {DB_PATH} ({db_size:.1f} MB)\n")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    try:
        main()
    except Exception as e:
        print(f"\n  FATAL: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
