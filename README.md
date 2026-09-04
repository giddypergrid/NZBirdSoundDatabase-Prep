# NZ Bird Sound, data prep and training

The offline half of the [NZ Bird Sound Database](https://nzbirddatabase.com). This repository turns
raw recordings and species text into the two artifacts the live backend loads at startup: an audio
classifier and a matrix of description embeddings.

| Repository | What it holds |
|---|---|
| [NZBirdSoundDatabase-AWS](https://github.com/giddypergrid/NZBirdSoundDatabase-AWS) | The deployed backend on ECS Fargate. **Start here.** |
| [NZBirdSoundDatabase-Backend](https://github.com/giddypergrid/NZBirdSoundDatabase-Backend) | The Django REST application |
| [NZBirdSoundDatabase-Frontend](https://github.com/giddypergrid/NZBirdSoundDatabase-Frontend) | The React client |
| this one | Data prep and model training |

## The pipeline

```
  MaterialsPrep/                                    BirdClassify/
    bird_audio.csv     ─┐                             run_autogluon.py
    train_audio/        ├─►  embedding/                     │
                        │      process_embeddings.py  ──────┴──►  trained_model/
                        │      BirdNET, 1024-d per clip           (loaded by the backend)
                        │
    bird_descriptions.csv
                        └─►  birdTextTraining/precompute_embeddings.py
                                    │
                                    └──►  embeddings/   (backend's /search-by-description/)
```

## Why the model is this shape

**BirdNET is frozen and used only as a feature extractor.** It is already trained on a very large
bird audio corpus, so a 3-second clip becomes 1024 numbers and the training problem drops from "learn
audio" to "classify a tabular row". That is what made this trainable on the data available.

**AutoGluon picks the classifier rather than me picking it.** It benchmarks LightGBM, XGBoost,
CatBoost, random forests and neural networks, then stacks a weighted ensemble. LightGBM dominated:
gradient-boosted trees handle high-dimensional tabular features well, which is exactly what a stack
of embeddings is.

**Description search is trained separately and precomputed.** Species descriptions are embedded once
with a Sentence-Transformer and cached as a matrix. At request time only the query is embedded, then
ranked by cosine similarity, so the search costs one small embedding call rather than a pass over the
corpus.

## The data is not in this repository

Audio, photos and trained weights are gitignored to stay under GitHub's 100 MB per file and 5 GB per
repository limits. They live in a private Google Drive folder.

| Artifact | Path | Size |
|---|---|---|
| Training audio clips | `MaterialsPrep/train_audio/<eBird>/*.ogg` | tens of GB |
| Reference photos | `MaterialsPrep/bird_pic/<eBird>/0.{jpeg,png}` | a few GB |
| Trained AutoGluon model | `BirdClassify/trained_model/` | ~500 MB |
| Scaler, label encoder, class mapping | `BirdClassify/trained_model/artifacts/` | small |
| Description embeddings | `birdTextTraining/embeddings/*.npy` | a few GB |

Description embeddings can be regenerated with `birdTextTraining/precompute_embeddings.py`. The
classifier can be retrained with `BirdClassify/train.py` given the audio.

---

Python, BirdNET (TFLite), AutoGluon, LightGBM, Sentence-Transformers, pandas, numpy.
