"""Export frozen training artifacts for the CPU API."""
import json
from pathlib import Path
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]


def read_poster(path):
    tmdb_id = int(path.stem)
    try:
        details = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    poster = details.get("poster_path")
    if details.get("id") == tmdb_id and poster:
        return tmdb_id, poster
    return None


def export():
    processed = ROOT / "data/processed"
    prepared = processed / "two_tower_32m"
    artifacts = ROOT / "artifacts"
    output = artifacts / "serving_32m"
    policy = json.loads((artifacts / "ranking/ranking_policy_32m.json").read_text())
    ids = np.load(prepared / "train_movie_ids.npy")
    catalogue = pd.read_parquet(processed / "movie_catalogue.parquet").set_index("movieId")
    genres = (
        catalogue["genres"].loc[ids].str.get_dummies(sep="|")
        .drop(columns=["(no genres listed)"], errors="ignore").sort_index(axis=1)
        .to_numpy(dtype=np.float32)
    )
    with np.load(artifacts / "sbert/movie_overview_embeddings_32m.npz") as data:
        np.testing.assert_array_equal(ids, data["movie_ids"])
        text, has_text = data["embeddings"], data["has_overview"]
    with np.load(artifacts / "wals/wals_32m.npz") as data:
        factors, alpha, regularization = (
            data["item_factors"], data["alpha"], data["regularization"]
        )
    np.testing.assert_array_equal(
        ids, np.load(processed / "train_positive_id_mappings_32m.npz")["movie_ids"]
    )
    checkpoint = torch.load(
        ROOT / "checkpoints/two_tower_32m/best.pt", map_location="cpu", weights_only=True
    )
    if int(checkpoint["global_step"]) != policy["two_tower_checkpoint_step"]:
        raise ValueError("Two-Tower checkpoint differs from the frozen ranking policy.")
    weights = checkpoint["model"]
    movie_embeddings = weights["movie_embedding.weight"][2:].numpy().copy()
    movie_stats = np.load(prepared / "movie_stats_snapshot.npy")
    vectors = []
    torch.set_num_threads(1)
    with torch.inference_mode():
        for start in range(0, len(ids), 2048):
            batch = slice(start, start + 2048)
            features = np.column_stack((
                movie_embeddings[batch], text[batch], genres[batch],
                has_text[batch], movie_stats[batch], np.ones(len(text[batch]), np.float32),
            ))
            hidden = torch.from_numpy(features)
            for layer in (0, 3, 5):
                hidden = torch.nn.functional.linear(
                    hidden, weights[f"movie_tower.{layer}.weight"],
                    weights[f"movie_tower.{layer}.bias"],
                )
                if layer != 5:
                    hidden = hidden.relu()
            vectors.append(hidden.numpy())

    popularity = pd.read_parquet(processed / "train_popularity_32m.parquet")
    popularity = popularity.sort_values(["positive_count", "movieId"], ascending=[False, True])
    arrays = {
        "ids": ids, "factors": factors, "alpha": alpha, "regularization": regularization,
        "movie_embeddings": movie_embeddings, "text": text, "has_text": has_text,
        "genres": genres, "movie_vectors": np.concatenate(vectors),
        "unknown_user": weights["user_embedding.weight"][0].numpy().copy(),
        "popularity": popularity["movieId"].to_numpy(),
    }
    for layer in (0, 3, 5):
        for part in ("weight", "bias"):
            arrays[f"user_{layer}_{part}"] = weights[f"user_tower.{layer}.{part}"].numpy()

    cache = ROOT / "data/metadata/tmdb/en-US"
    cache_paths = [path for path in cache.glob("*.json") if path.stem.isdecimal()]
    print(f"Reading poster paths from {len(cache_paths):,} cached responses.", flush=True)
    with ThreadPoolExecutor(max_workers=12) as pool:
        posters = dict(result for result in pool.map(read_poster, cache_paths) if result)

    movies = []
    for movie_id, title, genre_list, tmdb_id in catalogue[["title", "genres", "tmdbId"]].itertuples():
        year = re.search(r"\((\d{4})\)\s*$", title)
        movies.append({
            "movie_id": movie_id, "title": title,
            "release_year": int(year[1]) if year else None,
            "genres": genre_list.split("|") if genre_list != "(no genres listed)" else [],
            "poster_path": posters.get(int(tmdb_id)) if pd.notna(tmdb_id) else None,
        })

    print("Writing model and catalogue files.", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "model.npz", **arrays)
    for name, value in (("catalogue.json", movies), ("policy.json", policy)):
        (output / name).write_text(
            json.dumps(value, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
        )
    print(f"Exported {len(ids):,} model movies and {len(movies):,} searchable titles to {output}")


if __name__ == "__main__":
    export()

