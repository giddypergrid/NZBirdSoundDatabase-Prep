"""
Semantic bird search using pre-computed mxbai-embed-large-v1 embeddings.

Dual-embedding averaging
------------------------
Each bird is indexed TWICE — once against the ornithological CSV and
once against the plain-language CSV (see precompute_embeddings.py).
At query time we compute cosine similarity against both matrices and
average the two scores per bird. This "neutralises" the technical
slant of the main descriptions so everyday queries still score well.

"Always at least one result"
----------------------------
The caller ALWAYS gets `top_k` birds (default 4), sorted best-first.
Each hit carries a `strong_match` flag indicating whether its score
crosses the quality threshold (default 0.45) so the UI can style
weak-match results differently without ever showing "no results".

Usage (CLI):
    python search.py "bird with a sideways bent bill"
    python search.py "whistles at dawn in the forest" --top-k 10

Library:
    from search import BirdSemanticSearch
    searcher = BirdSemanticSearch()
    hits = searcher.search("noisy blue swamp bird")
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "mixedbread-ai/mxbai-embed-large-v1"
# mxbai recommends prefixing search queries with this instruction prompt.
QUERY_PROMPT = "Represent this sentence for searching relevant passages: "
EMBEDDINGS_DIR = Path(__file__).resolve().parent / "embeddings"
DEFAULT_THRESHOLD = 0.45
DEFAULT_TOP_K = 4


@dataclass
class BirdHit:
    eBird: str
    common_name: str
    scientific_name: str
    score: float
    best_field: str          # name | description | sound_description | naughty_description
    strong_match: bool       # score > threshold

    def to_dict(self) -> dict:
        return {
            "eBird": self.eBird,
            "common_name": self.common_name,
            "scientific_name": self.scientific_name,
            "score": round(float(self.score), 4),
            "best_field": self.best_field,
            "strong_match": self.strong_match,
        }


class BirdSemanticSearch:
    """Loads pre-computed chunk embeddings once and answers queries."""

    def __init__(
        self,
        embeddings_dir: Path = EMBEDDINGS_DIR,
        model_name: str = MODEL_NAME,
    ) -> None:
        emb_path = embeddings_dir / "chunk_embeddings.npy"
        emb_plain_path = embeddings_dir / "chunk_embeddings_plain.npy"
        meta_path = embeddings_dir / "chunk_meta.json"
        ids_path = embeddings_dir / "bird_ids.json"
        for p in (emb_path, meta_path, ids_path):
            if not p.is_file():
                raise FileNotFoundError(
                    f"Embeddings asset missing: {p}. "
                    f"Run `python precompute_embeddings.py` first."
                )

        self.embeddings: np.ndarray = np.load(emb_path)  # (N, 1024), normalized
        with open(meta_path, "r", encoding="utf-8") as f:
            self.chunk_meta: list[dict] = json.load(f)
        with open(ids_path, "r", encoding="utf-8") as f:
            self.bird_ids: list[dict] = json.load(f)

        # Plain-language matrix is optional — if absent, we gracefully
        # fall back to single-embedding scoring.
        self.embeddings_plain: np.ndarray | None = None
        if emb_plain_path.is_file():
            plain = np.load(emb_plain_path)
            if plain.shape != self.embeddings.shape:
                raise ValueError(
                    f"Plain embeddings shape {plain.shape} != ornithological "
                    f"shape {self.embeddings.shape}. Re-run precompute."
                )
            self.embeddings_plain = plain

        if self.embeddings.shape[0] != len(self.chunk_meta):
            raise ValueError(
                f"Embedding rows ({self.embeddings.shape[0]}) != "
                f"chunk_meta entries ({len(self.chunk_meta)}). "
                f"Re-run precompute_embeddings.py."
            )

        self._bird_by_ebird: dict[str, dict] = {b["eBird"]: b for b in self.bird_ids}
        self._chunk_ebirds: np.ndarray = np.array(
            [c["eBird"] for c in self.chunk_meta], dtype=object,
        )
        self._chunk_fields: np.ndarray = np.array(
            [c["field"] for c in self.chunk_meta], dtype=object,
        )

        self.model = SentenceTransformer(model_name)

    def _query_vector(self, query: str) -> np.ndarray:
        return self.model.encode(
            [QUERY_PROMPT + query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)[0]

    def search(
        self,
        query: str,
        threshold: float = DEFAULT_THRESHOLD,
        top_k: int = DEFAULT_TOP_K,
    ) -> List[BirdHit]:
        """Return up to `top_k` birds ranked by max per-field cosine similarity.

        Each hit's `strong_match` flag is True iff its score > threshold.
        Never returns an empty list for a non-empty query.
        """
        if not query or not query.strip():
            return []

        q = self._query_vector(query)
        scores_orn = self.embeddings @ q   # (N,) cosine sim
        if self.embeddings_plain is not None:
            scores_plain = self.embeddings_plain @ q
            # Average the two — "neutralises" the ornithological slant.
            chunk_scores = (scores_orn + scores_plain) / 2.0
        else:
            chunk_scores = scores_orn

        # One row per bird (field is always 'full'), so no aggregation needed
        # beyond direct lookup, but keep the dict form for API compatibility.
        best_score: dict[str, float] = {}
        best_field: dict[str, str] = {}
        for i, ebird in enumerate(self._chunk_ebirds):
            s = float(chunk_scores[i])
            if ebird not in best_score or s > best_score[ebird]:
                best_score[ebird] = s
                best_field[ebird] = self._chunk_fields[i]

        ranked = sorted(best_score.items(), key=lambda kv: kv[1], reverse=True)
        ranked = ranked[:max(1, int(top_k))]

        hits: list[BirdHit] = []
        for ebird, score in ranked:
            meta = self._bird_by_ebird.get(ebird, {})
            hits.append(BirdHit(
                eBird=ebird,
                common_name=meta.get("common_name", ""),
                scientific_name=meta.get("scientific_name", ""),
                score=score,
                best_field=best_field[ebird],
                strong_match=score > threshold,
            ))
        return hits


def _cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="Natural-language search query")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help=f"Strong-match threshold (default {DEFAULT_THRESHOLD})")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K,
                        help=f"Number of results (default {DEFAULT_TOP_K})")
    args = parser.parse_args()

    searcher = BirdSemanticSearch()
    hits = searcher.search(args.query, threshold=args.threshold, top_k=args.top_k)

    print(f"\nQuery: {args.query!r}   (strong match threshold: {args.threshold})\n")
    for i, h in enumerate(hits, 1):
        tag = "STRONG" if h.strong_match else "weak  "
        print(f"  {i:2d}.  [{tag}]  {h.score:.3f}  {h.eBird:10s}  "
              f"{h.common_name}  ({h.scientific_name})   via {h.best_field}")


if __name__ == "__main__":
    _cli()
