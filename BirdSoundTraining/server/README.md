# Bird Embedding Server — RunPod Deployment

Processes 123k bird audio files → 1024-dim BirdNET embeddings → **SQLite** `.db` file you can download.

**Server:** RunPod 4 vCPU / 8 GB RAM / Ubuntu

---

## Files

```
server/
├── config.env               # All tunable parameters
├── requirements.txt          # Python dependencies
├── setup.sh                  # One-time environment setup
├── run.sh                    # Start processing
├── process_embeddings.py     # Main script
└── README.md                 # This file
```

You also need to upload to the server:
- `bird_audio_cleaned.csv` — the CSV listing all audio files
- `train_audio/` — the extracted audio directory

---

## Step-by-step Instructions

### 1. Upload files to RunPod

From your local machine, upload the `server/` folder contents and data:

```bash
# Upload the script files (from your local BirdSoundTraining/server/ folder)
scp -r server/* <pod-user>@<pod-ip>:/workspace/

# Upload the CSV
scp bird_audio_cleaned.csv <pod-user>@<pod-ip>:/workspace/
```

For `train_audio/`, since you said you're already extracting the tar into `/workspace/train_audio` on the pod — that's perfect. The config already points there.

### 2. SSH into the pod

```bash
ssh <pod-user>@<pod-ip>
cd /workspace
```

### 3. Run setup (one time)

```bash
bash setup.sh
```

This installs system packages (`libsndfile1`), creates a Python venv, and installs all dependencies. Takes ~2-3 minutes.

### 4. Run processing

```bash
bash run.sh
```

You'll see output like:

```
==============================================================
  Bird Audio Embedding Processor — Server
==============================================================

  [1/5] Reading CSV ...
         123086 files listed.

  [2/5] Initializing SQLite ...
         0 embeddings already in DB.

  [3/5] Filtering already-done files ...
         0 skipped, 123086 to process.

  [4/5] Spawning 4 worker processes ...
         TFLite threads per worker: 1
         Batch commit size: 100

  [5/5] Processing ...

  ██████████░░░░░░░░░░░░░░░░░░░░   33.2%  ok:40882  skip:0  miss:0  err:0  [28.5/s  ETA 48m]
```

**Expected throughput:** ~25-30 files/s (4x your local speed).  
**Expected total time:** ~1-1.5 hours for 123k files.

### 5. Safe interruption

Press `Ctrl+C` at any time. Pending writes are committed. Re-running `bash run.sh` auto-skips already-processed files.

### 6. Download the result

When done, the output is a single SQLite file:

```bash
# From your LOCAL machine:
scp <pod-user>@<pod-ip>:/workspace/embeddings.db .
```

Expected size: ~500-600 MB for 123k embeddings.

---

## Config Reference (`config.env`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CSV_PATH` | `bird_audio_cleaned.csv` | Path to CSV (relative to workspace) |
| `AUDIO_DIR` | `train_audio` | Audio files directory |
| `DB_PATH` | `embeddings.db` | Output SQLite database |
| `NUM_WORKERS` | `4` | Parallel processes (set to vCPU count) |
| `TFLITE_THREADS` | `1` | Threads per TFLite inference (keep at 1 with multiprocessing) |
| `BATCH_COMMIT` | `100` | Rows per SQLite commit |
| `EMBEDDING_DIM` | `1024` | BirdNET embedding dimensions |
| `MAX_ERRORS_SHOWN` | `30` | Error details in final report |

---

## Reading the SQLite DB locally

```python
import sqlite3
import struct

conn = sqlite3.connect("embeddings.db")

# Get one embedding
row = conn.execute(
    "SELECT filename, ebird_code, embedding FROM bird_embeddings LIMIT 1"
).fetchone()

filename, ebird_code, blob = row
embedding = list(struct.unpack(f"{len(blob)//4}f", blob))
print(f"{filename}: {ebird_code}, dim={len(embedding)}")

conn.close()
```

---

## Troubleshooting

- **`libsndfile` error:** Run `apt-get install -y libsndfile1`
- **Out of memory:** Reduce `NUM_WORKERS` to 2 or 3 in `config.env`
- **Slow speed:** Check `htop` — all 4 CPUs should be near 100%
- **Re-run after crash:** Just run `bash run.sh` again — it skips existing
