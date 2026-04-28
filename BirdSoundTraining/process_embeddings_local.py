#!/usr/bin/env python3
"""
Bird Audio Embedding Processor
Processes bird audio files and stores embeddings in MySQL database.

Optimizations over original:
  - Sequential TF inference (TF models are NOT thread-safe)
  - Batch-load existing filenames upfront (1 query vs 123k queries)
  - Batch DB inserts (commit every N rows)
  - struct.pack for compact embedding serialization
  - Suppress birdnetlib print spam at the OS file-descriptor level
  - Clean single-line progress bar with ETA
"""

import os
import sys
import io
import csv
import struct
import time
from pathlib import Path
from typing import Optional, List
from contextlib import contextmanager

# ── Suppress noisy libraries BEFORE any TF/birdnet import ──
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import warnings
warnings.filterwarnings("ignore")

import logging
logging.disable(logging.CRITICAL)

import numpy as np
import mysql.connector
from mysql.connector import Error

# ─────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────
CSV_PATH = r"c:\Users\PC\Desktop\Github\Django\MaterialsPrep\bird_audio_cleaned.csv"
AUDIO_BASE_PATH = r"c:\Users\PC\Desktop\Github\Django\MaterialsPrep\train_audio"
DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "root",
    "database": "django",
}
EMBEDDING_DIM = 1024
BATCH_COMMIT_SIZE = 50  # commit to DB every N successful inserts
MAX_ERRORS_SHOWN = 20   # errors shown in the final report


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────
def fmt_time(seconds: float) -> str:
    """Human-readable duration string."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        m, s = divmod(int(seconds), 60)
        return f"{m}m {s}s"
    h, rem = divmod(int(seconds), 3600)
    m = rem // 60
    return f"{h}h {m}m"


def serialize_embedding(embedding: List[float]) -> bytes:
    """Pack a float list into compact binary (4 bytes/float)."""
    return struct.pack(f"{len(embedding)}f", *embedding)


@contextmanager
def silent():
    """Temporarily silence all Python-level stdout/stderr (covers birdnetlib prints)."""
    real_out, real_err = sys.stdout, sys.stderr
    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()
    try:
        yield
    finally:
        sys.stdout = real_out
        sys.stderr = real_err


# ─────────────────────────────────────────────────────────────
# Progress display
# ─────────────────────────────────────────────────────────────
class Progress:
    """Single-line progress bar with ETA and per-status counters."""

    def __init__(self, total: int):
        self.total = total
        self.processed = 0
        self.skipped = 0
        self.errors = 0
        self.not_found = 0
        self.start = time.time()
        self._last_draw = 0.0
        self.error_log: List[str] = []

    @property
    def done(self) -> int:
        return self.processed + self.skipped + self.errors + self.not_found

    def log_error(self, msg: str):
        if len(self.error_log) < MAX_ERRORS_SHOWN:
            self.error_log.append(msg)

    def tick(self, *, ok: bool = False, skip: bool = False,
             not_found: bool = False, error: bool = False, err_msg: str = ""):
        if ok:
            self.processed += 1
        elif skip:
            self.skipped += 1
        elif not_found:
            self.not_found += 1
            self.log_error(err_msg or "file not found")
        elif error:
            self.errors += 1
            self.log_error(err_msg or "unknown error")
        self._maybe_draw()

    def _maybe_draw(self, force: bool = False):
        now = time.time()
        if not force and (now - self._last_draw) < 0.5:
            return
        self._last_draw = now

        elapsed = now - self.start
        done = self.done
        pct = (done / self.total * 100) if self.total else 0

        # ETA
        if elapsed > 0 and done > 0 and done < self.total:
            rate = done / elapsed
            eta = fmt_time((self.total - done) / rate)
        elif done >= self.total:
            eta = "done"
        else:
            eta = "..."

        # Speed
        speed = f"{done / elapsed:.1f}/s" if elapsed > 0.1 else "---"

        # Bar
        w = 30
        filled = int(w * done / self.total) if self.total else 0
        bar = "█" * filled + "░" * (w - filled)

        line = (
            f"\r  {bar}  {pct:5.1f}%  "
            f"ok:{self.processed}  skip:{self.skipped}  "
            f"miss:{self.not_found}  err:{self.errors}  "
            f"[{speed}  ETA {eta}]   "
        )
        sys.stdout.write(line)
        sys.stdout.flush()

    def finish(self):
        self._maybe_draw(force=True)
        elapsed = time.time() - self.start
        print()  # newline after progress bar
        print()
        print("=" * 62)
        print("  COMPLETED")
        print("=" * 62)
        print(f"  Total rows in CSV : {self.total}")
        print(f"  Embedded (new)    : {self.processed}")
        print(f"  Skipped (exist)   : {self.skipped}")
        print(f"  File not found    : {self.not_found}")
        print(f"  Errors            : {self.errors}")
        print(f"  Wall time         : {fmt_time(elapsed)}")
        if self.total > 0 and elapsed > 0:
            print(f"  Throughput        : {self.done / elapsed:.1f} files/s")
        print("=" * 62)
        if self.error_log:
            print(f"\n  First {len(self.error_log)} error details:")
            for i, e in enumerate(self.error_log, 1):
                print(f"    {i:3d}. {e}")
        print()


# ─────────────────────────────────────────────────────────────
# Database
# ─────────────────────────────────────────────────────────────
class Database:
    def __init__(self, config: dict):
        self.conn = mysql.connector.connect(**config)
        self.cursor = self.conn.cursor()
        self._pending = 0

    def load_existing_filenames(self) -> set:
        """Load all already-processed filenames in one query."""
        self.cursor.execute("SELECT filename FROM bird_embeddings")
        return {row[0] for row in self.cursor.fetchall()}

    def insert(self, filename: str, ebird_code: str, blob: bytes):
        """Insert or update one embedding. Commits in batches."""
        self.cursor.execute(
            """INSERT INTO bird_embeddings (filename, ebird_code, embedding)
               VALUES (%s, %s, %s)
               ON DUPLICATE KEY UPDATE
                   ebird_code  = VALUES(ebird_code),
                   embedding   = VALUES(embedding),
                   updated_at  = CURRENT_TIMESTAMP""",
            (filename, ebird_code, blob),
        )
        self._pending += 1
        if self._pending >= BATCH_COMMIT_SIZE:
            self.conn.commit()
            self._pending = 0

    def flush(self):
        if self._pending:
            self.conn.commit()
            self._pending = 0

    def close(self):
        self.flush()
        self.cursor.close()
        self.conn.close()


# ─────────────────────────────────────────────────────────────
# Audio processing
# ─────────────────────────────────────────────────────────────
AUDIO_EXTENSIONS = (".flac", ".wav", ".mp3", ".ogg", ".m4a")


def find_audio_file(filename: str, ebird_code: str) -> Optional[str]:
    """Locate audio file inside the ebird_code subdirectory."""
    base = Path(AUDIO_BASE_PATH) / ebird_code
    direct = base / filename
    if direct.exists():
        return str(direct)
    stem = Path(filename).stem
    for ext in AUDIO_EXTENSIONS:
        p = base / (stem + ext)
        if p.exists():
            return str(p)
    return None


class EmbeddingExtractor:
    """
    Direct TFLite embedding extractor that bypasses birdnetlib's broken
    _return_embeddings (which fails on Windows/XNNPACK because intermediate
    tensors are freed after invoke).

    Fix: uses experimental_preserve_all_tensors=True so the 1024-dim
    embedding layer (output_index - 1) stays accessible after invoke.
    """

    def __init__(self, model_path: str, input_index: int, output_index: int):
        import tensorflow.lite as tflite
        self.interp = tflite.Interpreter(
            model_path=model_path,
            num_threads=2,
            experimental_preserve_all_tensors=True,
        )
        self.interp.allocate_tensors()
        self.input_index = input_index
        self.embedding_index = output_index - 1  # layer before classification head

    def _get_embedding_for_chunk(self, chunk: np.ndarray) -> np.ndarray:
        data = np.array([chunk], dtype="float32")
        self.interp.resize_tensor_input(self.input_index, list(data.shape))
        self.interp.allocate_tensors()
        self.interp.set_tensor(self.input_index, data)
        self.interp.invoke()
        return self.interp.get_tensor(self.embedding_index)[0]  # shape (1024,)

    def extract(self, audio_path: str, analyzer) -> Optional[List[float]]:
        """Read audio via birdnetlib, extract & average embeddings ourselves."""
        from birdnetlib import Recording

        with silent():
            rec = Recording(analyzer, audio_path)
            rec.read_audio_data()

        chunks = getattr(rec, "chunks", None)
        if not chunks or len(chunks) == 0:
            return None

        vectors = [self._get_embedding_for_chunk(c) for c in chunks]
        avg = np.mean(vectors, axis=0)
        if avg.shape[0] != EMBEDDING_DIM:
            return None
        return avg.tolist()


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
def load_csv(path: str):
    """Yield (filename, ebird_code) from the cleaned CSV."""
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fn = row.get("filename", "").strip()
            ec = row.get("eBird", "").strip()
            if fn and ec:
                yield fn, ec


def main():
    print()
    print("=" * 62)
    print("  Bird Audio Embedding Processor")
    print("=" * 62)

    # ── Step 1: Read CSV ──
    print("\n  [1/4] Reading CSV ...")
    rows = list(load_csv(CSV_PATH))
    total = len(rows)
    print(f"         {total} files listed in CSV.")

    # ── Step 2: Connect to DB and load existing ──
    print("\n  [2/4] Connecting to database ...")
    try:
        db = Database(DB_CONFIG)
    except Error as e:
        print(f"\n  FATAL: Cannot connect to MySQL — {e}")
        print("         Is the server running? Check DB_CONFIG in this script.")
        sys.exit(1)

    print("         Loading already-processed filenames ...")
    existing = db.load_existing_filenames()
    print(f"         {len(existing)} embeddings already in DB.")

    # ── Step 3: Load BirdNET analyzer & embedding extractor ──
    print("\n  [3/4] Loading BirdNET model (may take a moment) ...")
    with silent():
        from birdnetlib.analyzer import Analyzer
        analyzer = Analyzer()
    extractor = EmbeddingExtractor(
        model_path=analyzer.model_path,
        input_index=analyzer.input_layer_index,
        output_index=analyzer.output_layer_index,
    )
    print("         Model loaded.")

    # ── Step 4: Process ──
    print(f"\n  [4/4] Processing {total} files ...\n")
    progress = Progress(total)

    try:
        for filename, ebird_code in rows:
            # Skip if already in DB (instant set lookup)
            if filename in existing:
                progress.tick(skip=True)
                continue

            # Locate the audio file on disk
            audio_path = find_audio_file(filename, ebird_code)
            if audio_path is None:
                progress.tick(not_found=True,
                              err_msg=f"{filename} — not found in {ebird_code}/")
                continue

            # Extract embedding
            try:
                emb = extractor.extract(audio_path, analyzer)
            except Exception as e:
                progress.tick(error=True,
                              err_msg=f"{filename} — extraction: {str(e)[:100]}")
                continue

            if emb is None:
                progress.tick(error=True,
                              err_msg=f"{filename} — no embedding returned")
                continue

            # Insert into DB
            try:
                blob = serialize_embedding(emb)
                db.insert(filename, ebird_code, blob)
                existing.add(filename)  # remember so we don't re-check
                progress.tick(ok=True)
            except Exception as e:
                progress.tick(error=True,
                              err_msg=f"{filename} — DB insert: {str(e)[:100]}")

    except KeyboardInterrupt:
        print("\n\n  Interrupted by user. Flushing pending DB writes ...")

    db.close()
    progress.finish()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n  FATAL: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
