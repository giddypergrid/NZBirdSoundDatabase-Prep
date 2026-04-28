"""
Reads all *_metadata.csv files from audio_metadata/ and produces a single
bird_audio.csv ready for MySQL LOAD DATA import.

Transformation rules:
  - Strip the eBird-prefix folder from filename  (e.g. "pipipi1/xxx.flac" → "xxx.flac")
  - primary_label  → eBird column
  - secondary_labels: Python list literal → JSON array (double-quoted)
  - Parse station / recording_mode / recording_datetime from the filename
    when the name matches  {STATION}_{MODE}_{YYMMDD}_{HHMMSS}_{CHUNK}.{ext}
  - file_type = file extension
"""

import ast
import csv
import glob
import json
import os
import re
from datetime import datetime

METADATA_DIR = os.path.join(os.path.dirname(__file__), "audio_metadata")
OUTPUT_FILE  = os.path.join(os.path.dirname(__file__), "bird_audio.csv")

# Pattern for 001-style filenames:
#   STATION_MODE_YYMMDD_HHMMSS_CHUNK.ext   (6-digit date)
#   STATION_MODE_YYYYMMDD_HHMMSS_CHUNK.ext (8-digit date)
FILENAME_RE = re.compile(
    r"^(?P<station>[A-Z0-9]+)_(?P<mode>[A-Z]+)_"
    r"(?P<date>\d{6,8})_"
    r"(?P<HH>\d{2})(?P<MM>\d{2})(?P<SS>\d{2})_"
    r"\d+\.(?P<ext>\w+)$"
)


def parse_secondary_labels(raw: str) -> str:
    """Convert Python list literal string to a JSON array string."""
    raw = raw.strip()
    if not raw or raw == "[]":
        return "[]"
    try:
        items = ast.literal_eval(raw)
        return json.dumps(items)
    except (ValueError, SyntaxError):
        return "[]"


def parse_filename_fields(bare_filename: str) -> dict:
    """Extract station, recording_mode, recording_datetime, file_type from filename."""
    m = FILENAME_RE.match(bare_filename)
    ext = bare_filename.rsplit(".", 1)[-1] if "." in bare_filename else ""

    if m:
        date_str = m["date"]
        HH, MM, SS = int(m["HH"]), int(m["MM"]), int(m["SS"])
        try:
            if len(date_str) == 8:  # YYYYMMDD
                year = int(date_str[:4])
                mm   = int(date_str[4:6])
                dd   = int(date_str[6:8])
            else:  # YYMMDD
                year = 2000 + int(date_str[:2])
                mm   = int(date_str[2:4])
                dd   = int(date_str[4:6])
            dt = datetime(year, mm, dd, HH, MM, SS)
            dt_str = dt.strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            dt_str = ""
        return {
            "station": m["station"],
            "recording_mode": m["mode"],
            "recording_datetime": dt_str,
            "file_type": ext,
        }
    else:
        return {
            "station": "",
            "recording_mode": "",
            "recording_datetime": "",
            "file_type": ext,
        }


def process_metadata_file(filepath: str) -> list[dict]:
    """Read one *_metadata.csv and return a list of bird_audio rows."""
    rows = []
    with open(filepath, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_filename = row["filename"].strip()

            # Strip eBird prefix folder
            bare = raw_filename.split("/", 1)[-1] if "/" in raw_filename else raw_filename

            ebird = row["primary_label"].strip()
            sec_labels = parse_secondary_labels(row["secondary_labels"])
            fields = parse_filename_fields(bare)

            rows.append({
                "filename": bare,
                "eBird": ebird,
                "secondary_labels": sec_labels,
                "station": fields["station"],
                "recording_mode": fields["recording_mode"],
                "file_type": fields["file_type"],
                "recording_datetime": fields["recording_datetime"],
            })
    return rows


def main():
    pattern = os.path.join(METADATA_DIR, "*_metadata.csv")
    files = sorted(glob.glob(pattern))

    if not files:
        print(f"No *_metadata.csv files found in {METADATA_DIR}")
        return

    print(f"Found {len(files)} metadata file(s):")
    for f in files:
        print(f"  - {os.path.basename(f)}")

    all_rows = []
    for filepath in files:
        rows = process_metadata_file(filepath)
        print(f"  {os.path.basename(filepath)}: {len(rows):,} rows")
        all_rows.extend(rows)

    # Write output CSV with a row-index column (matches original format)
    header = ["", "filename", "eBird", "secondary_labels",
              "station", "recording_mode", "file_type", "recording_datetime"]

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(header)
        for idx, row in enumerate(all_rows, start=1):
            writer.writerow([
                idx,
                row["filename"],
                row["eBird"],
                row["secondary_labels"],
                row["station"],
                row["recording_mode"],
                row["file_type"],
                row["recording_datetime"],
            ])

    print(f"\nWrote {len(all_rows):,} total rows to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
