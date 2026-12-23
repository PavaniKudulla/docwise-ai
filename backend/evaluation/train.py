"""Learns the weights of the light reranker from the tuning articles.

    python -m evaluation.train
"""
import json
import tempfile
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from app.config import Settings
from app.light import FEATURES, MODEL_FILE, LightReranker
from app.service import ChatService
from app.store import Store

from .data import holds_answer, large_and_small


def collect(service, sets):
    """For every question, the signals of its candidates and which ones hold the answer."""
    groups = []
    for test in sets:
        document_id = service.add_document("train", "train.txt", test.document.encode())
        service.wait()
        index = service.index_for("train", [document_id])
        for items, answerable in ((test.normal, True), (test.unrelated, False)):
            for item in items:
                scores, coverage = index.keywords.search(item.question)
                found, closest = service.light_candidates(index, item.question, scores)
                if found:
                    signals = service.light.signals(item.question, index, found, scores, coverage, closest)
                    right = np.array([answerable and holds_answer(item, index.chunks[i]["text"]) for i in found])
                    groups.append((signals, right, answerable))
    return groups


def main():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        settings = Settings(db_path=str(Path(folder) / "train.db"), search_models="light",
                            qdrant_url="", qdrant_path=":memory:")
        service = ChatService(settings, Store(settings.db_path))
        service.light = LightReranker(service.models.embed_light, {"weights": [0] * len(FEATURES), "bias": 0, "limit": 0})
        kinds = [collect(service, sets) for sets in large_and_small("tuning", 1000).values()]
    groups = [g for kind in kinds for g in kind]
    learned = LogisticRegression(max_iter=5000).fit(
        np.vstack([g[0] for g in groups]), np.concatenate([g[1] for g in groups]))
    model = {"weights": learned.coef_[0].round(4).tolist(), "bias": round(float(learned.intercept_[0]), 4), "limit": 0}
    light = LightReranker(None, model)

    def quality(limit):
        """Right passage in the top 4, plus unrelated questions refused."""
        points = []
        for kind in kinds:
            hits, refused = [], []
            for signals, right, answerable in kind:
                chance = light.score(signals)
                shown = chance.max() >= limit
                if answerable:
                    hits.append(shown and right[np.argsort(-chance)[:4]].any())
                else:
                    refused.append(not shown)
            points += [np.mean(hits), np.mean(refused)]
        return float(np.mean(points))
    model["limit"] = round(max(np.arange(0.02, 0.6, 0.01), key=quality).item(), 2)
    MODEL_FILE.write_text(json.dumps({"features": FEATURES, **model}, indent=2) + "\n")
    print(f"Learned from {len(groups):,} questions. Saved {MODEL_FILE.name}:")
    for name, weight in zip(FEATURES, model["weights"]):
        print(f"  {name:32}{weight:8.2f}")
    print(f"  {'limit for an answer':32}{model['limit']:8.2f}")


if __name__ == "__main__":
    main()
