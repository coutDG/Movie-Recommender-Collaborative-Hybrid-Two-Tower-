import json
import logging

import numpy as np

logger = logging.getLogger(__name__)


class Recommender:
    def __init__(self, bundle):
        with np.load(bundle / "model.npz", allow_pickle=False) as data:
            self.arrays = dict(data)
        self.policy = json.loads((bundle / "policy.json").read_text(encoding="utf-8"))
        catalogue = json.loads((bundle / "catalogue.json").read_text(encoding="utf-8"))
        self.movies = {movie["movie_id"]: movie for movie in catalogue}
        self.search_titles = [(movie["title"].casefold(), movie["movie_id"]) for movie in catalogue]
        self.ids = self.arrays["ids"]
        self.rows = {int(movie_id): row for row, movie_id in enumerate(self.ids)}
        self.popularity = self.arrays["popularity"].tolist()
        self.factors = self.arrays["factors"]
        self.alpha = float(self.arrays["alpha"])
        self.wals_base = self.factors.T @ self.factors
        self.wals_base.flat[:: self.wals_base.shape[0] + 1] += float(self.arrays["regularization"])

    def search(self, query, limit):
        starts, contains = [], []
        query = query.strip().casefold()
        if not query:
            return []
        for title, movie_id in self.search_titles:
            if title.startswith(query):
                starts.append(movie_id)
                if len(starts) == limit:
                    break
            elif len(contains) < limit and query in title:
                contains.append(movie_id)
        return [self.movies[movie_id] for movie_id in (starts + contains)[:limit]]

    def wals_scores(self, rows):
        liked = self.factors[rows]
        lhs = self.wals_base + (self.alpha - 1) * (liked.T @ liked)
        user = np.linalg.solve(lhs, self.alpha * liked.sum(axis=0))
        return self.factors @ user

    def tower_scores(self, rows):
        data = self.arrays
        text_rows = rows[data["has_text"][rows].astype(bool)]
        text = data["text"][text_rows].mean(axis=0) if text_rows.size else np.zeros(384, np.float32)
        user = np.concatenate((
            data["unknown_user"], data["movie_embeddings"][rows].mean(axis=0),
            text, data["genres"][rows].mean(axis=0),
            np.array([bool(text_rows.size), 0, 0, 0, 0], dtype=np.float32),
        ))
        for layer in (0, 3, 5):
            user = data[f"user_{layer}_weight"] @ user + data[f"user_{layer}_bias"]
            if layer != 5:
                user = np.maximum(user, 0)
        return data["movie_vectors"] @ user

    def popular(self, excluded, limit):
        result = []
        for movie_id in self.popularity:
            if movie_id not in excluded:
                result.append(dict(self.movies[movie_id], ranking_score=None,
                                   retrieval_channels=["popularity"]))
                if len(result) == limit:
                    break
        return result

    def recommend(self, liked, watched, limit):
        excluded = set(liked) | set(watched)
        rows = np.array(
            [self.rows[movie_id] for movie_id in dict.fromkeys(liked) if movie_id in self.rows][-50:],
            dtype=np.intp,
        )
        if not rows.size:
            return "popularity", self.popular(excluded, limit)

        blocked = [self.rows[movie_id] for movie_id in excluded if movie_id in self.rows]
        scores_by_id, channels_by_id = {}, {}
        active = []
        for channel, scorer in (("wals", self.wals_scores), ("two_tower", self.tower_scores)):
            weight = self.policy["rrf_weights"][channel]
            if not weight:
                continue
            try:
                scores = scorer(rows)
                if not np.isfinite(scores).all():
                    raise FloatingPointError("Non-finite model scores.")
            except (np.linalg.LinAlgError, FloatingPointError):
                logger.exception("Skipping failed recommendation channel %s", channel)
                continue
            scores[blocked] = -np.inf
            order = np.lexsort((self.ids, -scores))[:self.policy["candidates_per_channel"]]
            active.append(channel)
            for rank, row in enumerate(order, start=1):
                if not np.isfinite(scores[row]):
                    break
                movie_id = int(self.ids[row])
                scores_by_id[movie_id] = (
                    scores_by_id.get(movie_id, 0) + weight / (self.policy["rrf_k"] + rank)
                )
                channels_by_id.setdefault(movie_id, []).append(channel)

        if not scores_by_id:
            return "popularity", self.popular(excluded, limit)
        ranked = sorted(scores_by_id, key=lambda movie_id: (-scores_by_id[movie_id], movie_id))
        return ("weighted_rrf" if len(active) > 1 else active[0]), [
            dict(self.movies[movie_id], ranking_score=scores_by_id[movie_id],
                 retrieval_channels=channels_by_id[movie_id])
            for movie_id in ranked[:limit]
        ]

