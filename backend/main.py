import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .recommender import Recommender
from .schemas import RecommendationRequest
from .semantic import SemanticSearch

DEFAULT_BUNDLE = Path(__file__).resolve().parents[1] / "artifacts/serving_32m"


@asynccontextmanager
async def lifespan(app):
    app.state.engine = Recommender(Path(os.getenv("SERVING_BUNDLE", str(DEFAULT_BUNDLE))))
    directory = Path(os.getenv("SEMANTIC_MODEL_DIR", str(DEFAULT_BUNDLE.parent / "semantic_encoder")))
    app.state.semantic = SemanticSearch(directory, app.state.engine) if directory.is_dir() else None
    yield


app = FastAPI(title="Cutlist Recommendation API", lifespan=lifespan)
origins = [origin.strip() for origin in os.getenv("CORS_ORIGINS", "").split(",") if origin.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                   allow_headers=["Content-Type"])


@app.get("/health")
def health(request: Request):
    engine = request.app.state.engine
    return {"status": "ok", "model_movies": len(engine.ids),
            "two_tower_step": engine.policy["two_tower_checkpoint_step"]}


@app.post("/recommendations")
def recommend(payload: RecommendationRequest, request: Request):
    mode, movies = request.app.state.engine.recommend(
        payload.liked_movie_ids, payload.watched_movie_ids, payload.top_k,
    )
    return {"mode": mode, "recommendations": movies}


@app.get("/recommendations/popular")
def popular(request: Request, top_k: int = Query(20, ge=1, le=20)):
    return {"mode": "popularity",
            "recommendations": request.app.state.engine.popular(set(), top_k)}


@app.get("/movies/search")
def search(request: Request, q: str = Query(min_length=1, max_length=200),
           limit: int = Query(20, ge=1, le=50),
           genre: str | None = Query(default=None, max_length=32)):
    return {"movies": request.app.state.engine.search(q, limit, genre)}


@app.get("/movies/semantic")
def semantic_search(request: Request, q: str = Query(min_length=3, max_length=500),
                    genre: str | None = Query(default=None, max_length=32),
                    limit: int = Query(24, ge=1, le=50)):
    query = q.strip()
    if len(query) < 3:
        raise HTTPException(422, "Enter at least three characters.")
    semantic = request.app.state.semantic
    if semantic is None:
        raise HTTPException(503, "Semantic search is unavailable.")
    movies, source = semantic.search(query, genre, limit)
    return {"movies": movies, "source": source}


@app.get("/movies/{movie_id}")
def movie(movie_id: int, request: Request):
    result = request.app.state.engine.movies.get(movie_id)
    if result is None:
        raise HTTPException(404, "Movie not found.")
    return result



# Serve the UI with the API in local checkouts. The Render image contains only the API.
frontend = DEFAULT_BUNDLE.parents[1] / "frontend"
if frontend.is_dir():
    app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
