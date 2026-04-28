# Bird Sound Embedding Processor

Processes bird audio files and stores 1024-dimensional embeddings in MySQL database.

## Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Create Database
Run the setup script or execute the SQL schema manually:
```bash
# Option 1: Using batch script
setup_database.bat

# Option 2: Manual
mysql -u root -p < schema.sql
```

### 3. Run Processing
```bash
python process_embeddings.py
```

## Configuration

Edit `process_embeddings.py` to modify:
- `CSV_PATH`: Path to bird_audio_cleaned.csv
- `AUDIO_BASE_PATH`: Directory containing audio files
- `DB_CONFIG`: Database connection settings
- `MAX_WORKERS`: Number of concurrent workers (default: 4)

## Features

- **Progress Tracking**: Real-time progress bar with ETA
- **Skip Existing**: Automatically skips files with existing embeddings
- **Concurrent Processing**: Multi-threaded for efficiency
- **Error Handling**: Logs errors without stopping processing
- **Memory Efficient**: Processes files one-by-one, batches database commits

## Output

```
[████████████████████████████████████████] 100.00% | Processed: 12345 | Skipped:  100 | Errors:   10 | ETA: 0s
```
