# Cutlist

Cutlist is a movie recommender trained on MovieLens 32M. Pick movies you liked, mark the ones you've already watched, and get up to 20 recommendations. The interface also has title search and semantic description search with a starter-movie keyword fallback.

**[Open the live Movie Recommender](https://movie-recommender-collaborative-hyb.vercel.app/)**

## How recommendations work

```mermaid
flowchart TD
    UI["Cutlist UI · liked and watched MovieLens IDs"] --> API["FastAPI · POST /recommendations"]
    API --> Seeds{"Any liked movies in the model catalogue?"}
    Seeds -->|Yes| WALS["WALS · estimate viewer factors from liked movies"]
    Seeds -->|Yes| TT["Two-Tower · encode liked movies into a viewer vector"]
    WALS --> F["Weighted reciprocal rank fusion"]
    TT --> F
    Seeds -->|No| Popular["Training-set popularity"]
    F --> Results["Return up to 20 unseen picks"]
    Popular --> Results
    UI -. "API unavailable" .-> Local["Browser fallback · Item-CF or popularity"]
    Local --> Results
```

WALS and Two-Tower each score the 34,640 movies with at least one rating of 4 stars or higher in the training split. The API filters liked and watched movies before taking the top 100 from each channel, then fuses the rankings with **75% WALS**, **25% Two-Tower**, and an RRF constant of **60**. If one channel fails, the other can still return picks. The same exclusions apply to popularity and the browser fallback.

### Two-Tower at inference

```mermaid
flowchart LR
    Likes["Up to 50 known likes"] --> Pool["Mean of movie ID embeddings, SBERT vectors, and genres"]
    Pool --> User["User tower"]
    New["Unknown-user embedding and feature availability flags"] --> User
    Id["Movie ID embedding"] --> Movie["Movie tower"]
    Meta["SBERT overview vector and genres"] --> Movie
    Stats["Rating statistics at the training cutoff"] --> Movie
    User --> UV["64-dimensional viewer vector"]
    Movie --> MV["Precomputed 64-dimensional movie vectors"]
    UV --> Dot["Dot product scores"]
    MV --> Dot
```

The model learned from positive targets of 4 stars or higher. Ratings across the full scale contribute to the prior-rating statistics used in training. A new browser session supplies likes and watched IDs, so the API uses the learned unknown-user embedding and marks viewer rating statistics as unavailable. Movie overview embeddings are exported with the serving bundle. The recommendation endpoint uses them without running an encoder. The semantic endpoint uses a quantized MiniLM query encoder and compares the query against the saved overview embeddings with cosine similarity. With `QDRANT_URL` and a read-only `QDRANT_API_KEY` configured on Render, it searches the `cutlist_movies` collection of 86,002 vectors and falls back to the local index if Qdrant is unavailable.

## Evaluation

The [evaluation notebook](notebooks/12_evaluate_collaborative_32m.ipynb) uses chronological train, validation, and test splits. LightGBM was fit on earlier validation requests, then its stopping point and the RRF weights were selected on later validation requests. The final test sampled 10,000 positive interactions and counted targets outside the model catalogue as misses. Each request had one hidden target and used only earlier likes as history.

| Method | Test hits | Hit@20 | NDCG@20 |
| --- | ---: | ---: | ---: |
| **Weighted RRF** | **1,481** | **14.81%** | **0.0617** |
| WALS | 1,430 | 14.30% | 0.0591 |
| LightGBM ranker | 1,352 | 13.52% | 0.0563 |
| Equal-weight RRF | 1,295 | 12.95% | 0.0539 |
| Item-CF | 1,132 | 11.32% | 0.0473 |
| Two-Tower | 910 | 9.10% | 0.0395 |
| Popularity | 671 | 6.71% | 0.0273 |

Hit@20 is the share of requests where the hidden movie appears in the first 20 results. NDCG@20 gives more credit to hits near the top. Catalogue coverage was **87.83%** on this test sample. Among the 8,783 requests whose target was in the catalogue, weighted RRF reached **16.86% Hit@20**.

The separate **100 sampled negatives** test ranks one held-out movie against 100 alternatives per request. Equal-weight RRF reached **96.72% Hit@20**, weighted RRF **94.61%**, and WALS **94.43%** on those 8,783 requests. Those results measure performance within 101 options. The table above measures retrieval and ranking across the model catalogue.

## Run locally

Use Python 3.11 from the repository root.

```powershell
python -m pip install -r backend/requirements.txt
$env:OPENBLAS_NUM_THREADS = "1"
python -m uvicorn backend.main:app --port 8000
```

Open [Cutlist](http://127.0.0.1:8000/) or the [interactive API docs](http://127.0.0.1:8000/docs).

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Verify the serving bundle loaded |
| `POST /recommendations` | Submit `liked_movie_ids`, `watched_movie_ids`, and optional `top_k` |
| `GET /recommendations/popular` | Get popular movies from the training data |
| `GET /movies/search?q=shawshank` | Search 87,585 catalogue titles |
| `GET /movies/semantic?q=casino+heist` | Find films by plot description when the query encoder is available |
| `GET /movies/{movie_id}` | Get catalogue details for a MovieLens ID |

To test semantic search locally, use the Docker image or set `SEMANTIC_MODEL_DIR` to a folder containing the MiniLM `tokenizer.json` and quantized `model.onnx` downloaded by the Dockerfile.

## Deployment

- **Render** builds the CPU API using [render.yaml](render.yaml) and the [Dockerfile](Dockerfile). The image includes the 82 MiB [inference bundle](artifacts/serving_32m), and Render checks `/health`.
- **Vercel** serves the [frontend](frontend) as a static site. Import the repository with Root Directory set to `frontend` and set the Vercel environment variable `CUTLIST_API_URL` to the Render HTTPS origin. Set `CORS_ORIGINS` on Render to the exact Vercel origin and then verify a recommendation from the deployed site.

Training data and checkpoints stay local. The [notebooks](notebooks) document data preparation, training, and evaluation. [backend/export_bundle.py](backend/export_bundle.py) exports the frozen serving bundle from the local artifacts.

Movie ratings come from MovieLens. Metadata and posters come from TMDB. This product uses the TMDB API but is not endorsed or certified by TMDB.
