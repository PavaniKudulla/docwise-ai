"""A very small reranker that needs no download and answers in milliseconds.

It looks at seven simple signals for each passage and adds them up with learned weights
(logistic regression). The result is a chance from 0 to 1 that the passage holds the answer.
The weights are in light_model.json. "python -m evaluation.train" creates that file.
"""
import json
import re
from pathlib import Path

import numpy as np

from .retrieval import STOPWORDS, stem, tokens

MODEL_FILE = Path(__file__).with_name("light_model.json")
FEATURES = ["question words", "question words in one sentence", "word pairs", "closest sentence",
            "closest words", "keyword score", "lead over others"]


def content_words(text: str) -> list[str]:
    return list(dict.fromkeys(w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS))


class LightReranker:
    def __init__(self, embed, model: dict | None = None):
        self.embed = embed  # turns texts into unit vectors
        model = model or json.loads(MODEL_FILE.read_text())
        self.weights, self.bias, self.limit = np.array(model["weights"]), model["bias"], model["limit"]
        self._words: dict[str, np.ndarray] = {}

    def word_vectors(self, words: list[str]) -> np.ndarray:
        if len(self._words) > 200_000:
            self._words.clear()
        cache = self._words
        new = [w for w in words if w not in cache]
        found = dict(zip(new, self.embed(new))) if new else {}
        cache.update(found)
        return np.stack([found[w] if w in found else cache[w] for w in words])

    def signals(self, question: str, index, candidates: list[int], keyword_scores, coverage, closest) -> np.ndarray:
        asked = set(tokens(question))
        rarity = {w: index.keywords.rarity(w) for w in asked}
        total = sum(rarity.values()) or 1.0
        ordered = tokens(question)
        pairs = set(zip(ordered, ordered[1:]))
        words = content_words(question)
        word_weight = np.array([rarity.get(stem(w), 1.0) for w in words])
        question_vectors = self.word_vectors(words) if words else None

        rows = []
        for i in candidates:
            text = index.texts[i]
            in_passage = tokens(text)
            one_sentence = max((sum(rarity[w] for w in asked & s) for s in index.sentence_words(i)), default=0) / total
            shared = len(pairs & set(zip(in_passage, in_passage[1:]))) / max(len(pairs), 1)
            passage_words = content_words(text)
            closest_words = 0.0
            if question_vectors is not None and passage_words:
                # Like ColBERT: match every question word with its closest word in the passage.
                best = (question_vectors @ self.word_vectors(passage_words).T).max(axis=1)
                closest_words = float(best @ word_weight / word_weight.sum())
            rows.append([coverage[i], one_sentence, shared, closest[i], closest_words, keyword_scores[i]])
        table = np.array(rows, dtype=float)
        table[:, 5] /= max(table[:, 5].max(), 1e-9)
        ranked = np.sort(table[:, 4])[::-1]
        return np.column_stack([table, table[:, 4] - ranked[min(3, len(ranked) - 1)]])

    def score(self, signals: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-(signals @ self.weights + self.bias)))
