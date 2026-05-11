# MaterialsPrep

Prepares all source material for the NZ Bird Sound ML pipeline:
reference images, training audio, and BirdNET audio embeddings.

---

## Folder layout

| Path | Contents |
|---|---|
| `bird_audio.csv` | Master list of every audio file + eBird code |
| `train_audio/<eBird>/*.ogg` | Raw training audio (gitignored — obtain from Google Drive) |
| `bird_pic/<eBird>/0.jpeg` | Reference photos (gitignored — obtain from Google Drive) |
| `embedding/` | Audio → 1024-d embedding pipeline |
| `embedding/embeddings.db` | Output SQLite database (gitignored — produced by pipeline) |

---

## Audio embedding pipeline

**Script:** `embedding/process_embeddings.py`  
**Output:** `embedding/embeddings.db` — SQLite table `bird_embeddings`

### How it works

For each audio file listed in `bird_audio.csv`:

1. **Load** — librosa loads the file at 48 kHz mono (BirdNET's native rate).
2. **Trim** — if the clip is longer than 3 s, strip the first and last 0.5 s.
   These edge regions are almost always microphone noise or handling noise,
   not bird call — removing them improves embedding quality.
3. **Chunk** — split the remaining audio into 3-second windows (144 000 samples).
   Any short tail chunk is zero-padded to 3 s rather than discarded, so even
   very short recordings contribute a sample.
4. **Embed** — each chunk is passed through the BirdNET TFLite model to extract
   the 1024-dimensional intermediate layer (one index before the classification
   head).
5. **Average** — chunk embeddings are mean-pooled into a single 1024-d vector
   stored per file. One row in the DB = one audio file = one bird species.

> **Why trim?** BirdNET was trained on clean field recordings. The first/last
> 0.5 s of a recording frequently contains recorder activation noise or wind
> transients that push the embedding away from the true species signature.
> Trimming before pooling consistently reduces intra-class variance.

### Configuration — `embedding/config.env`

| Key | Default | Meaning |
|---|---|---|
| `CSV_PATH` | `../bird_audio.csv` | Input manifest |
| `AUDIO_DIR` | `../train_audio` | Root of `<eBird>/<file>` tree |
| `DB_PATH` | `embeddings.db` | Output SQLite file |
| `NUM_WORKERS` | `16` | Parallel worker processes |
| `TFLITE_THREADS` | `1` | TFLite threads per worker (keep at 1 with many workers) |
| `BATCH_COMMIT` | `100` | SQLite rows committed per transaction |
| `TRIM_SECONDS` | `0.5` | Seconds stripped from each end |
| `MIN_TRIM_DURATION` | `3.0` | Only trim if clip is longer than this (seconds) |
| `EMBEDDING_DIM` | `1024` | BirdNET embedding size |

### Running

```
cd MaterialsPrep/embedding
python process_embeddings.py
```

The script is **resumable** — already-embedded files are skipped on re-run.
If some files errored (too short, corrupt), fix the issue and re-run; only
the failed files will be retried.

---

## Other scripts

| Script | Purpose |
|---|---|
| `fetch_bird_images.py` | Download reference images from xeno-canto / eBird |
| `generate_bird_audio.py` | Download training audio clips |
| `load_descriptions.py` | Load bird description text used by semantic search |
