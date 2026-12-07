"""CPU query encoding for the existing MiniLM overview vectors."""
import http.client
import json
import logging
import os
from threading import Lock
from urllib.parse import urlsplit

import numpy as np


logger = logging.getLogger(__name__)


class SemanticSearch:
    def __init__(self, directory, engine):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.engine = engine
        self.qdrant = urlsplit(os.getenv("QDRANT_URL", "").strip().rstrip("/"))
        self.qdrant_key = os.getenv("QDRANT_API_KEY", "").strip()
        self.qdrant_enabled = (
            self.qdrant.scheme == "https"
            and self.qdrant.hostname is not None
            and self.qdrant.hostname.endswith(".cloud.qdrant.io")
            and not (self.qdrant.path or self.qdrant.username or self.qdrant.query or self.qdrant.fragment)
            and bool(self.qdrant_key)
        )
        if (self.qdrant.netloc or self.qdrant_key) and not self.qdrant_enabled:
            logger.warning("Qdrant configuration is incomplete or invalid; using local semantic search.")
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.no_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(
            str(directory / "model.onnx"), sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {item.name for item in self.session.get_inputs()}
        self.lock = Lock()
        self.available = engine.arrays["has_text"].astype(bool)
        self.genre_rows = {}
        for row in np.flatnonzero(self.available):
            for genre in engine.movies[int(engine.ids[row])]["genres"]:
                self.genre_rows.setdefault(genre, []).append(row)

    def search(self, query, genre, limit):
        with self.lock:
            encoded = self.tokenizer.encode(query)
            inputs = {
                "input_ids": [encoded.ids],
                "attention_mask": [encoded.attention_mask],
                "token_type_ids": [encoded.type_ids],
            }
            tokens = self.session.run(None, {
                name: np.asarray(inputs[name], dtype=np.int64) for name in self.input_names
            })[0][0]
            vector = np.average(tokens, axis=0, weights=encoded.attention_mask)
            vector = (vector / np.linalg.norm(vector)).astype(np.float32)
        if self.qdrant_enabled:
            try:
                return self.search_qdrant(vector, genre, limit), "qdrant"
            except (OSError, http.client.HTTPException, ValueError, KeyError):
                logger.warning("Qdrant search failed; using the local index.")
        scores = self.engine.arrays["text"] @ vector
        rows = np.flatnonzero(self.available) if genre is None else np.asarray(
            self.genre_rows.get(genre, []), dtype=np.intp
        )
        order = np.lexsort((self.engine.ids[rows], -scores[rows]))[:limit]
        return [
            dict(self.engine.movies[int(self.engine.ids[row])], similarity=float(scores[row]))
            for row in rows[order]
        ], "local"

    def search_qdrant(self, vector, genre, limit):
        body = {"query": vector.tolist(), "limit": limit, "with_payload": False}
        if genre is not None:
            body["filter"] = {"must": [{"key": "genres", "match": {"value": genre}}]}
        connection = http.client.HTTPSConnection(
            self.qdrant.hostname, self.qdrant.port or 443, timeout=5
        )
        try:
            connection.request(
                "POST", "/collections/cutlist_movies/points/query",
                body=json.dumps(body),
                headers={"api-key": self.qdrant_key, "Content-Type": "application/json"},
            )
            response = connection.getresponse()
            if response.status != 200:
                raise ValueError(f"Qdrant returned HTTP {response.status}.")
            points = json.load(response)["result"]["points"]
        finally:
            connection.close()
        return [
            dict(self.engine.movies[point["id"]], similarity=point["score"])
            for point in points
        ]
