# MaterialsPrep / embedding

Convert every `train_audio/<eBird>/<filename>` into a **1024-dim BirdNET
embedding** and store the results in a single SQLite file (`embeddings.db`).

## Layout

```
MaterialsPrep/
├── bird_audio.csv          # input: (filename, eBird, ...)
├── train_audio/<eBird>/*   # input: raw audio files
└── embedding/
    ├── process_embeddings.py
    ├── config.env
    ├── requirements.txt
    └── embeddings.db       # output (created on first run)
```

## Install

From this folder:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`birdnetlib` downloads the BirdNET TFLite model automatically on first use.

## Configure

Edit `config.env`. Paths are resolved relative to this folder.

- `CSV_PATH`       default `../bird_audio.csv`
- `AUDIO_DIR`      default `../train_audio`
- `DB_PATH`        default `embeddings.db`
- `NUM_WORKERS`    `1` for Windows debugging, `4` on a 4-vCPU server
- `TFLITE_THREADS` threads inside each inference call
- `BATCH_COMMIT`   SQLite rows per transaction

## Run

```powershell
python process_embeddings.py
```

The script is **resumable**: filenames already present in
`bird_embeddings.filename` are skipped, so you can Ctrl+C and restart.

## Output schema

```sql
CREATE TABLE bird_embeddings (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    filename   TEXT    NOT NULL UNIQUE,
    ebird_code TEXT    NOT NULL,
    embedding  BLOB    NOT NULL,   -- struct.pack('1024f', *vec)
    created_at TEXT    DEFAULT (datetime('now'))
);
```

Deserialize with:

```python
import struct, numpy as np
vec = np.array(struct.unpack("1024f", blob), dtype=np.float32)
```

## Notes

- A separate TFLite interpreter is created with
  `experimental_preserve_all_tensors=True` and the embedding tensor is
  pulled from `output_layer_index - 1`. This is required on Windows
  where XNNPACK frees intermediate tensors after `invoke()` and breaks
  `birdnetlib`'s built-in `_return_embeddings`.
- Audio chunking is still handled by `birdnetlib.Recording.read_audio_data()`.
- Per-file embedding is the **mean across chunks**.
