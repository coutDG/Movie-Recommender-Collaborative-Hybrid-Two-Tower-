"""CPU query encoding for the existing MiniLM overview vectors."""
from threading import Lock

import numpy as np


class SemanticSearch:
    def __init__(self, directory, engine):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.engine = engine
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
            scores = self.engine.arrays["text"] @ vector
        rows = np.flatnonzero(self.available) if genre is None else np.asarray(
            self.genre_rows.get(genre, []), dtype=np.intp
        )
        order = np.lexsort((self.engine.ids[rows], -scores[rows]))[:limit]
        return [
            dict(self.engine.movies[int(self.engine.ids[row])], similarity=float(scores[row]))
            for row in rows[order]
        ]
