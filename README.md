# NZ Bird Sound — Data Prep & Training

Source code for the **data preparation and ML training** pipelines behind the
NZ Bird Sound project. The deployed application lives in two sibling repos:

- 🦤 **Backend (Django REST API)** — [`NZBirdSoundDatabase-Backend`](https://github.com/giddypergrid/NZBirdSoundDatabase-Backend)
- 🎨 **Frontend (React)** — separate repo (private, ask owner for access)

The deployed system at <https://api.nzbirddatabase.com> consumes the artefacts
produced by scripts in this repo (CSVs, embeddings, classifier weights).

---

## What's in this repo

| Folder | Contents | Purpose |
|---|---|---|
| `MaterialsPrep/` | Reference CSVs + prep scripts + audio embedding pipeline | Source-of-truth metadata; turns raw audio into 1024-d BirdNET vectors |
| `BirdClassify/` | AutoGluon training pipeline | Trains the audio → eBird-code classifier from those vectors |
| `birdTextTraining/` | Sentence-Transformer trainer + search code | Pre-computes text embeddings; powers `/search-by-description/` semantic search at runtime |

## End-to-end pipeline

```
MaterialsPrep/                              BirdClassify/
  bird_audio.csv  ──┐                         run_autogluon.py
  train_audio/      ├── embedding/              │
                    │   process_embeddings.py ──┴──► trained_model/  (consumed by backend)
                    │
  bird_descriptions.csv
                    │
                    └──► birdTextTraining/precompute_embeddings.py
                              │
                              └──► embeddings/  (consumed by backend's /search-by-description/)
```

---

## ⚠️ What's NOT in this repo

To stay under GitHub's 100 MB-per-file / 5 GB-per-repo limits, all **binary /
dataset files are gitignored**. They must be obtained out-of-band before any
script will run:

| Artefact | Path | Approx size | How to obtain |
|---|---|---|---|
| Bird reference photos | `MaterialsPrep/bird_pic/<eBird>/0.{jpeg,png}` | a few GB | Google Drive |
| Training audio clips | `MaterialsPrep/train_audio/<eBird>/*.ogg` | tens of GB | Google Drive |
| Trained AutoGluon model | `BirdClassify/trained_model/` | ~500 MB | Google Drive (or re-train via `BirdClassify/train.py`) |
| Classifier artefacts | `BirdClassify/trained_model/artifacts/{scaler,label_encoder}.pkl` + `class_mapping.json` | small | (in same Drive folder) |
| Description embeddings | `birdTextTraining/embeddings/*.npy` | a few GB | Run `birdTextTraining/precompute_embeddings.py` OR Drive |

> **Source of truth**: a private Google Drive shared folder.
> Owner: **Sun Ziyuan** ([@giddypergrid](https://github.com/giddypergrid)).
> Request access if not already shared.

---