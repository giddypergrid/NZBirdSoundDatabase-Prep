# birdTextTraining

Semantic search over the 139 New Zealand bird descriptions using the
[`mixedbread-ai/mxbai-embed-large-v1`](https://huggingface.co/mixedbread-ai/mxbai-embed-large-v1)
model (1024-dim vectors).

The workflow is **pre-compute once, then search cheaply**:

1. Read **two** CSVs in `MaterialsPrep/`:
   - `bird_descriptions.csv` — the rich ornithological descriptions
     (jargon, Māori names, conservation codes, etc.)
   - `bird_descriptions_plain.csv` — the same birds rewritten in
     **plain everyday language** with jargon stripped out
   Then merge in common/scientific names from `bird_naming_map.csv`
   (used for display only — never fed to the encoder).
2. Build **one labeled document per bird** for each CSV (see "Document
   format" below) — no chunking.
3. Encode every document with `mxbai-embed-large-v1` and L2-normalize,
   producing **two** `(N, 1024)` matrices: ornithological and plain.
4. Save both matrices to disk alongside shared metadata.
5. At query time, encode the user's text once (with mxbai's instruction
   prompt) and dot-product it against **both** matrices. Average the
   two per-bird scores → a "neutralised" similarity that works for both
   technical and everyday queries.

## Why this approach

### Full document, not chunks

Earlier versions split each bird's description into small clause-level
chunks and aggregated results with a per-bird MAX score. This was a
workaround for older sentence-average models (MPNet) that would dilute
short query matches inside long text.

`mxbai-embed-large-v1` is trained on **document-level retrieval**
(MTEB state-of-the-art) and handles multi-sentence context gracefully,
so we now feed it the **whole bird document** and trust the model to
find relevance anywhere inside. Benefits:

- Simpler pipeline: 1 embedding per bird instead of ~10
- Faster queries: single dot product, no per-bird max aggregation
- Better context: the model sees description + sound together,
  so it can reason across fields (e.g. "red bird that whistles" picks
  up description and sound clues simultaneously)

### Document format

Each bird becomes one labeled blob, in this exact order:

```
description: <naughty_description>. <description>
sound: <sound_description>
```

- `naughty_description` is prepended as the first sentence of the
  description so personality cues (e.g. "steals hikers' lunches")
  influence the overall document vector without needing its own row.
- Explicit `description:` / `sound:` labels help the encoder
  distinguish the type of information — an established trick for
  retrieval-focused embedders.
- **`common_name` and `scientific_name` are deliberately excluded**
  from the embedded text. Proper names carry little semantic signal
  for description-based queries (the user typing "red bird that
  whistles" isn't trying to match the token "Robin") and including
  them can bias scoring toward name tokens over described features.
  Names are still stored in `bird_ids.json` for display lookup.
- Empty fields are skipped so the document never contains dangling
  labels.

### Dual-embedding neutralisation

The rich ornithological text in `bird_descriptions.csv` is packed with
technical vocabulary — `dabbling duck`, `passerine`, `Nationally
Critical`, Māori names in parentheses, conservation-status phrases.
That's great when a birder types a technical query, but it can
drown out **everyday** phrasing (e.g. *"a big duck with a spoon-shaped
beak"* matches poorly against a doc full of `spatulate bill lamellae`).

To fix this without losing the rich text, we maintain a **parallel
plain-language CSV** — `bird_descriptions_plain.csv` — where every
bird is rewritten in short everyday prose:

| Ornithological | Plain |
|---|---|
| "The Australasian Shoveler (kuruwhengi) is a medium-sized dabbling duck with a huge spatulate bill. Breeding males wear a blue-grey head with a bold white eye-crescent…" | "A medium duck with a big wide spoon-shaped beak. Males have a blue-grey head, white face crescent, and rusty sides. A fancy duck with a spoon for a face." |

Both CSVs produce a `(138, 1024)` embedding matrix. At query time:

```
score_final(bird) = (cos(q, emb_orn[bird]) + cos(q, emb_plain[bird])) / 2
```

This averaging has three useful properties:

- **Technical queries** still match well — the ornithological vector
  carries them, and the plain vector usually still has some signal.
- **Everyday queries** get a big boost — the plain vector matches them
  directly, and the ornithological vector still contributes partial
  signal on shared nouns.
- **Noise cancels out** — spurious high similarity on one matrix
  (e.g. a shared Māori name) gets halved by the other matrix not
  reinforcing it, so false positives drop.

The plain CSV is **not** imported into the Django DB — it lives only
in `MaterialsPrep/` as training data for the embedding pipeline.

### Query-time instruction prompt

`mxbai-embed-large-v1` is an **asymmetric retrieval model** — queries
and documents are encoded slightly differently. Queries should be
prefixed with:

```
Represent this sentence for searching relevant passages: <your query>
```

`search.py` handles this automatically via the `QUERY_PROMPT`
constant. Documents are indexed plain.

## Two-tier result logic

The `search()` function is designed so the caller **always gets
results**:

| Tier | Rule | Output |
|---|---|---|
| 1. Threshold | `score > threshold` (default **0.45**) flagged as `strong_match=True` | every hit, sorted best-first, capped by `top_k` |
| 2. Weak hits | below threshold | still returned, but flagged `strong_match=False` |

The UI can render weak matches in a muted style or label them
"closest guess" so the user understands no strong match was found.

## Files

| File | Purpose |
|---|---|
| `requirements.txt` | Python deps (pandas, numpy, sentence-transformers, torch, jupyter) |
| `precompute_embeddings.py` | Encode every bird from **both** CSVs and write `chunk_embeddings.npy` + `chunk_embeddings_plain.npy` + metadata |
| `precompute_embeddings.ipynb` | Notebook version of the pipeline for step-by-step inspection |
| `search.py` | `BirdSemanticSearch` library + CLI |
| `embeddings/` | Created at runtime; do not edit by hand |

## Setup

```powershell
cd birdTextTraining
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> The first run downloads the model (~670 MB) into your Hugging Face
> cache (`%USERPROFILE%\.cache\huggingface`). Subsequent runs are
> offline-friendly.

## 1. Pre-compute embeddings

```powershell
python precompute_embeddings.py
```

Reads:
- `..\MaterialsPrep\bird_descriptions.csv` (ornithological)
- `..\MaterialsPrep\bird_descriptions_plain.csv` (plain language)
- `..\MaterialsPrep\bird_naming_map.csv` (display names)

and writes:

```
birdTextTraining/embeddings/
    chunk_embeddings.npy         # (138, 1024) ornithological, normalized
    chunk_embeddings_plain.npy   # (138, 1024) plain-language, normalized
    chunk_meta.json              # one {eBird, field="full"} entry per bird
    bird_ids.json                # list of {eBird, common_name, scientific_name}
```

Both embedding matrices have **identical row order** (same bird on
row *i* in both), which is what lets `search.py` average scores
element-wise.

Re-run this script whenever either CSV changes **or the model changes**.

> The primary file is still called `chunk_embeddings.npy` (not
> `bird_embeddings.npy`) for backward compatibility. There is exactly
> one "chunk" per bird per CSV — the full document.
> If `chunk_embeddings_plain.npy` is missing, `search.py` gracefully
> falls back to single-embedding (ornithological-only) scoring.

### Step-by-step inspection (notebook)

For debugging or understanding the pipeline, open
`precompute_embeddings.ipynb` and run cells one at a time. You can
inspect `df`, the generated documents, and the embeddings between
steps.

## 2. Search from the command line

```powershell
python search.py "bird with a sideways bent bill"
python search.py "whistles at dawn in deep forest" --threshold 0.35 --top-k 5
python search.py "the one that steals my boots on ski fields"
```

Example output:

```
Query: 'bird with a sideways bent bill'   (strong match threshold: 0.45)

   1.  [STRONG]  0.712  wrybil1     Wrybill  (Anarhynchus frontalis)   via full
   2.  [weak  ]  0.487  blfdot1     Black-fronted Dotterel  (Charadrius melanops)   via full
```

The `via full` suffix shows which field matched — now always `full`
since each bird has a single combined document.

## 3. Use it from Python / Django

```python
from birdTextTraining.search import BirdSemanticSearch

searcher = BirdSemanticSearch()          # load once at startup
hits = searcher.search("noisy blue swamp bird", threshold=0.45, top_k=10)

for h in hits:
    print(h.to_dict())
# [{'eBird': 'purswa6', 'common_name': 'Pukeko', ..., 'strong_match': True}, ...]
```

Each `BirdHit` has `eBird`, `common_name`, `scientific_name`, `score`,
`best_field`, and a `strong_match` flag. `.to_dict()` is
JSON-serializable and ready to ship to the frontend.

## 4. Frontend integration

The React frontend (`bird_sound_frontend`) enforces input constraints
before hitting the API:

- **Minimum 3 words** — prevents single-token queries that score
  unreliably.
- **Maximum 200 words** — comfortably inside mxbai's 512-token
  (~350-word) context window with headroom for the instruction prompt.
  Longer inputs are rejected with a user-facing validation message
  rather than being silently truncated by the model.

See `bird_sound_frontend/src/helpers/useBirdSearch.ts`.

## Tuning the threshold

`mxbai-embed-large-v1` with the instruction prompt typically gives:

- `> 0.70` — near-exact topical match
- `0.50 – 0.70` — clearly relevant
- `0.35 – 0.50` — loosely related
- `< 0.35` — unrelated

The **0.45** default is a reasonable "relevant enough to display as a
strong match" cutoff. Loosen to `0.30` to show more "maybe"
candidates, or tighten to `0.55` for strict matches only.

## Migration notes

If you're coming from the MPNet-based version:

| Old | New |
|---|---|
| `all-mpnet-base-v2` (768-dim) | `mxbai-embed-large-v1` (1024-dim) |
| Per-clause chunks (~10/bird) | One document per bird |
| `MAX` aggregation per bird | Direct per-bird score |
| Plain query encoding | `"Represent this sentence..."` prompt |
| ~420 MB download | ~670 MB download |

You **must** re-run `precompute_embeddings.py` after upgrading — old
768-dim embeddings are incompatible with the new 1024-dim query
vectors and `search.py` will refuse to load a mismatched matrix.
