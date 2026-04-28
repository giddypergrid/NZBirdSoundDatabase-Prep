"""
Download bird photos from iNaturalist into bird_pic/ using scientific names.

Re-runnable: skips birds that already have TARGET_IMAGES files.
             only downloads missing indices (e.g. if 0.jpeg exists but 1-4 are missing).
Gentle:      1.5 s delay between API calls, retries with backoff on errors.

Usage:
  python fetch_bird_images.py                # process all birds
  python fetch_bird_images.py --target 5     # 5 images per bird (default)
  python fetch_bird_images.py --only "Tui"   # process a single bird by CommonName
"""

import argparse
import csv
import os
import sys
import time
import urllib.request
import urllib.error
import urllib.parse
import json
from pathlib import Path
from typing import Optional

SCRIPT_DIR   = Path(__file__).resolve().parent
CSV_PATH     = SCRIPT_DIR / "bird_naming_map.csv"
PIC_ROOT     = SCRIPT_DIR / "bird_pic"
INAT_API     = "https://api.inaturalist.org/v1"
IMAGE_EXTS   = (".jpeg", ".jpg", ".png", ".webp")
REQUEST_DELAY = 1.5        # seconds between API requests
RETRY_DELAYS  = [3, 10, 30]  # backoff for retries
TARGET_IMAGES = 5


def existing_indices(folder: Path) -> set[int]:
    """Return set of image indices already present in a folder."""
    found = set()
    if not folder.exists():
        return found
    for f in folder.iterdir():
        if f.suffix.lower() in IMAGE_EXTS:
            try:
                found.add(int(f.stem))
            except ValueError:
                pass
    return found


def api_get(url: str) -> dict:
    """GET JSON from iNaturalist with retries and backoff."""
    headers = {
        "User-Agent": "BirdSoundNZ-ImageFetcher/1.0 (educational project)",
        "Accept": "application/json",
    }
    last_err = None
    for attempt, delay in enumerate([0] + RETRY_DELAYS):
        if delay:
            print(f"        retry {attempt} in {delay}s ...", flush=True)
            time.sleep(delay)
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode())
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as e:
            last_err = e
            # If we get a 429 (too many requests), wait longer
            if hasattr(e, 'code') and e.code == 429:
                print(f"        rate-limited (429), backing off ...", flush=True)
                time.sleep(30)
    raise last_err


def download_image(url: str, dest: Path) -> bool:
    """Download a single image file. Returns True on success."""
    headers = {
        "User-Agent": "BirdSoundNZ-ImageFetcher/1.0 (educational project)",
    }
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
            if len(data) < 1000:  # too small, probably an error page
                return False
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            return True
    except Exception:
        return False


def find_taxon_id(scientific_name: str) -> Optional[int]:
    """Search iNaturalist for a taxon by scientific name, return its ID."""
    query = scientific_name.strip()
    url = f"{INAT_API}/taxa?q={urllib.parse.quote(query)}&rank=species&per_page=5"
    data = api_get(url)

    results = data.get("results", [])
    if not results:
        return None

    # Prefer exact scientific name match
    query_lower = query.lower().strip()
    for r in results:
        name = (r.get("name") or "").lower().strip()
        if name == query_lower:
            return r["id"]

    return results[0]["id"]  # fallback to top result


def get_photo_urls(scientific_name: str, count: int) -> list[str]:
    """
    Two-step approach:
      1. /taxa?q=...  → get taxon_id
      2. /observations?taxon_id=...&photos=true  → get observation photos
    Returns up to `count` unique large-size photo URLs.
    """
    taxon_id = find_taxon_id(scientific_name)
    if taxon_id is None:
        return []

    time.sleep(REQUEST_DELAY)  # pause between the two API calls

    # Fetch research-grade observations with photos, sorted by votes (quality)
    url = (
        f"{INAT_API}/observations"
        f"?taxon_id={taxon_id}"
        f"&photos=true"
        f"&quality_grade=research"
        f"&order=desc&order_by=votes"
        f"&per_page={count * 2}"  # fetch extra in case some fail
        f"&only_id=false"
    )
    data = api_get(url)

    photo_urls = []
    seen = set()
    for obs in data.get("results", []):
        for photo in obs.get("photos", []):
            url = photo.get("url") or ""
            if not url:
                continue
            # Upgrade to large size
            url = url.replace("/square.", "/large.").replace("/medium.", "/large.")
            if url not in seen:
                seen.add(url)
                photo_urls.append(url)
            if len(photo_urls) >= count:
                return photo_urls

    return photo_urls


def guess_ext(url: str) -> str:
    """Guess file extension from URL."""
    path = url.split("?")[0].lower()
    for ext in IMAGE_EXTS:
        if path.endswith(ext):
            return ext
    return ".jpeg"  # default


def process_bird(ebird: str, scientific_name: str, target: int) -> str:
    """
    Download images for one bird. Returns status string.
    Statuses: 'complete', 'partial', 'no_photos', 'error'
    """
    folder = PIC_ROOT / ebird
    have = existing_indices(folder)

    if len(have) >= target:
        return "complete"

    need = sorted(set(range(target)) - have)

    try:
        photo_urls = get_photo_urls(scientific_name, target)
    except Exception as e:
        print(f"    API error: {e}")
        return "error"

    if not photo_urls:
        return "no_photos"

    downloaded = 0
    for idx in need:
        if idx >= len(photo_urls):
            break
        url = photo_urls[idx]
        ext = guess_ext(url)
        dest = folder / f"{idx}{ext}"

        if download_image(url, dest):
            downloaded += 1
            time.sleep(0.5)  # small delay between image downloads
        else:
            print(f"    failed to download index {idx}")

    have_now = existing_indices(folder)
    if len(have_now) >= target:
        return "complete"
    elif downloaded > 0:
        return "partial"
    else:
        return "no_photos"


def load_birds(csv_path: Path) -> list[dict]:
    birds = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            birds.append({
                "common_name": row["CommonName"].strip(),
                "scientific_name": row["ScientificName"].strip(),
                "eBird": row["eBird"].strip(),
            })
    return birds


def main():
    parser = argparse.ArgumentParser(description="Fetch bird images from iNaturalist")
    parser.add_argument("--target", type=int, default=TARGET_IMAGES,
                        help=f"Target number of images per bird (default {TARGET_IMAGES})")
    parser.add_argument("--only", type=str, default=None,
                        help="Process only this bird (by CommonName)")
    args = parser.parse_args()

    birds = load_birds(CSV_PATH)
    if args.only:
        birds = [b for b in birds if b["common_name"].lower() == args.only.lower()]
        if not birds:
            print(f"No bird found with CommonName = '{args.only}'")
            sys.exit(1)

    stats = {"complete": 0, "partial": 0, "no_photos": 0, "error": 0, "skipped": 0}
    total = len(birds)

    print(f"Processing {total} birds, target {args.target} images each.\n")

    for i, bird in enumerate(birds):
        cn = bird["common_name"]
        sn = bird["scientific_name"]
        eb = bird["eBird"]
        folder = PIC_ROOT / eb
        have = len(existing_indices(folder))

        prefix = f"[{i+1}/{total}] {cn} ({eb})"

        if have >= args.target:
            print(f"{prefix}  ({have}/{args.target}) skipped")
            stats["skipped"] += 1
            continue

        print(f"{prefix}  ({have}/{args.target}) fetching ...", end=" ", flush=True)
        status = process_bird(eb, sn, args.target)
        have_now = len(existing_indices(folder))
        print(f"-> {have_now}/{args.target}  [{status}]")
        stats[status] = stats.get(status, 0) + 1

        time.sleep(REQUEST_DELAY)

    print(f"\n--- Summary ---")
    print(f"  Skipped (already complete): {stats['skipped']}")
    print(f"  Completed this run:         {stats['complete']}")
    print(f"  Partial (some downloaded):   {stats['partial']}")
    print(f"  No photos found on iNat:    {stats['no_photos']}")
    print(f"  Errors (re-run to retry):   {stats['error']}")


if __name__ == "__main__":
    main()
