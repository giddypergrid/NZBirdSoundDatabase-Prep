"""
Pre-compute sentence-transformer embeddings for every bird in
MaterialsPrep, using `mxbai-embed-large-v1` (1024-dim).

Dual-encoding strategy: encode each bird TWICE against the same model —
once from the ornithological CSV (`bird_descriptions.csv`) and once from
a plain-language CSV (`bird_descriptions_plain.csv`). At search time,
similarity is averaged across the two to "neutralise" the technical
slant of the main descriptions (e.g. 'dabbling duck', 'Nationally
Critical', Maori names) so everyday queries still score well.

Each bird becomes a single labeled document (see `build_document`) with
`naughty_description` folded into the `description:` section. Common
and scientific names are stored separately in `bird_ids.json` for
display lookup only — they are NOT fed to the encoder.

Outputs (written to birdTextTraining/embeddings/):
    chunk_embeddings.npy         float32 (N, 1024), L2-normalized
                                 (ornithological)
    chunk_embeddings_plain.npy   float32 (N, 1024), L2-normalized
                                 (plain-language). Same row order.
    chunk_meta.json              list of {eBird, field="full"}
    bird_ids.json                list of
                                 {eBird, common_name, scientific_name}

Usage:
    python precompute_embeddings.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


MODEL_NAME = "mixedbread-ai/mxbai-embed-large-v1"
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = BASE_DIR.parent / "MaterialsPrep" / "bird_descriptions.csv"
DEFAULT_PLAIN_CSV = BASE_DIR.parent / "MaterialsPrep" / "bird_descriptions_plain.csv"
DEFAULT_MAP = BASE_DIR.parent / "MaterialsPrep" / "bird_naming_map.csv"
OUTPUT_DIR = BASE_DIR / "embeddings"


def build_document(row: pd.Series) -> str:
    """Build a single labeled text document for one bird.

    Layout:
        description: <naughty_description>. <description>
        sound: <sound_description>

    Empty fields are skipped so the document never contains dangling labels.
    """
    description = str(row.get("description", "") or "").strip()
    sound = str(row.get("sound_description", "") or "").strip()
    naughty = str(row.get("naughty_description", "") or "").strip()

    if naughty and description:
        merged_description = naughty.rstrip(".") + ". " + description
    else:
        merged_description = naughty or description

    parts: list[str] = []
    if merged_description:
        parts.append(f"description: {merged_description}")
    if sound:
        parts.append(f"sound: {sound}")

    return "\n".join(parts)


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"CSV not found: {path}")
    print(f"Loading {path}")
    df = pd.read_csv(path).fillna("")
    print(f"  {len(df)} rows")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=str(DEFAULT_CSV),
                        help="Ornithological descriptions CSV.")
    parser.add_argument("--plain-csv", default=str(DEFAULT_PLAIN_CSV),
                        help="Plain-language descriptions CSV.")
    parser.add_argument("--naming-map", default=str(DEFAULT_MAP))
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    # ------- load ornithological CSV (defines canonical bird order) -------
    df_orn = _load_csv(Path(args.csv))

    # ------- merge naming map for display metadata -------
    map_path = Path(args.naming_map)
    if map_path.is_file():
        print(f"Merging naming map from {map_path}")
        name_df = pd.read_csv(map_path).rename(columns={
            "CommonName": "common_name",
            "ScientificName": "scientific_name",
            "ExtraName": "extra_name",
        })
        name_df = name_df.drop_duplicates(subset=["eBird"], keep="first")
        df_orn = df_orn.merge(
            name_df[["eBird", "common_name", "scientific_name"]],
            on="eBird", how="left",
        )
    else:
        print(f"(no naming map at {map_path})")
        df_orn["common_name"] = ""
        df_orn["scientific_name"] = ""
    df_orn = df_orn.fillna("")

    # ------- load plain CSV and align to ornithological row order -------
    df_plain_raw = _load_csv(Path(args.plain_csv))
    plain_by_ebird = {row["eBird"]: row for _, row in df_plain_raw.iterrows()}

    missing = [b for b in df_orn["eBird"] if b not in plain_by_ebird]
    if missing:
        raise ValueError(
            f"{len(missing)} eBird codes in {args.csv} have no row in "
            f"{args.plain_csv}: {missing[:5]}..."
        )

    # ------- build documents & metadata -------
    docs_orn: list[str] = []
    docs_plain: list[str] = []
    chunk_meta: list[dict] = []
    bird_ids: list[dict] = []

    for _, row in df_orn.iterrows():
        bird_ids.append({
            "eBird": row["eBird"],
            "common_name": row.get("common_name", ""),
            "scientific_name": row.get("scientific_name", ""),
        })
        docs_orn.append(build_document(row))
        docs_plain.append(build_document(plain_by_ebird[row["eBird"]]))
        chunk_meta.append({"eBird": row["eBird"], "field": "full"})

    print(f"\n  {len(docs_orn)} ornithological documents")
    print(f"  {len(docs_plain)} plain documents")
    print("\nExample (ornithological):\n" + "-" * 40)
    print(docs_orn[0])
    print("-" * 40)
    print("Example (plain):\n" + "-" * 40)
    print(docs_plain[0])
    print("-" * 40 + "\n")

    # ------- encode (single model load, two passes) -------
    print(f"Loading model `{args.model}` ...")
    model = SentenceTransformer(args.model)

    def _encode(docs: list[str], label: str) -> np.ndarray:
        print(f"Encoding {len(docs)} {label} documents ...")
        return model.encode(
            docs,
            batch_size=args.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

    emb_orn = _encode(docs_orn, "ornithological")
    emb_plain = _encode(docs_plain, "plain")

    # ------- write -------
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    emb_path = out_dir / "chunk_embeddings.npy"
    emb_plain_path = out_dir / "chunk_embeddings_plain.npy"
    meta_path = out_dir / "chunk_meta.json"
    ids_path = out_dir / "bird_ids.json"

    np.save(emb_path, emb_orn)
    np.save(emb_plain_path, emb_plain)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(chunk_meta, f, ensure_ascii=False, indent=2)
    with open(ids_path, "w", encoding="utf-8") as f:
        json.dump(bird_ids, f, ensure_ascii=False, indent=2)

    # clean up legacy file from the old single-embedding approach
    legacy = out_dir / "bird_embeddings.npy"
    if legacy.exists():
        legacy.unlink()
        print(f"  removed legacy {legacy.name}")

    print(f"\nWrote {emb_path}        shape={emb_orn.shape}")
    print(f"Wrote {emb_plain_path}  shape={emb_plain.shape}")
    print(f"Wrote {meta_path}  ({len(chunk_meta)} entries)")
    print(f"Wrote {ids_path}  ({len(bird_ids)} birds)")
    print("Done.")


if __name__ == "__main__":
    main()
