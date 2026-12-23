"""Stores and searches embeddings in Qdrant. The text itself stays in SQLite.

Every point has the id of its passage in SQLite and the id of its document, so a search
only sees the documents that were asked about. Three collections are used:
sentences (one small vector per sentence), passages (larger models only) and pictures.
"""
import re
import threading
from contextlib import contextmanager

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client import models as q

from .config import Settings

SENTENCES, PICTURES = "sentences", "pictures"
PREFIX = "answer_desk_"


class VectorsUnavailable(RuntimeError):
    pass


def passages_of(embed_model: str) -> str:
    """Vectors of different models cannot be compared, so each model gets its own collection."""
    return "passages_" + re.sub(r"\W+", "_", embed_model).lower()


def _in(document_ids) -> q.Filter:
    return q.Filter(must=[q.FieldCondition(key="document_id", match=q.MatchAny(any=list(document_ids)))])


class VectorStore:
    def __init__(self, settings: Settings):
        self.remote = bool(settings.qdrant_url)
        if self.remote:
            self._client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None, timeout=30)
        elif settings.qdrant_path == ":memory:":
            self._client = QdrantClient(location=":memory:")
        else:
            # Runs inside this program. Only one program at a time can open the folder.
            self._client = QdrantClient(path=settings.qdrant_path, force_disable_check_same_thread=True)
        self._known: set[str] = set()
        self._lock = threading.RLock()  # the built-in version is not made for several threads

    @contextmanager
    def _use(self):
        if not self.remote:
            self._lock.acquire()
        try:
            yield self._client
        except Exception as error:
            raise VectorsUnavailable(f"Qdrant request failed: {type(error).__name__}: {error}") from error
        finally:
            if not self.remote:
                self._lock.release()

    def _exists(self, client, name: str) -> bool:
        if name not in self._known and client.collection_exists(PREFIX + name):
            self._known.add(name)
        return name in self._known

    def _create(self, client, name: str, size: int):
        with self._lock:
            if self._exists(client, name):
                return
            # A passage has many sentence vectors. Its score is that of its best sentence.
            many = q.MultiVectorConfig(comparator=q.MultiVectorComparator.MAX_SIM) if name == SENTENCES else None
            client.create_collection(PREFIX + name, vectors_config=q.VectorParams(
                size=size, distance=q.Distance.COSINE, multivector_config=many))
            if self.remote:  # the built-in version has no use for it
                client.create_payload_index(PREFIX + name, "document_id", q.PayloadSchemaType.KEYWORD)
            self._known.add(name)

    def add(self, name: str, document_id: str, ids: list[int], vectors: list, step: int = 256):
        """For SENTENCES, each item of vectors is a table with one row per sentence."""
        if not ids:
            return
        with self._use() as client:
            self._create(client, name, np.shape(vectors[0])[-1])
        for start in range(0, len(ids), step):
            points = [q.PointStruct(id=i, vector=np.asarray(v).tolist(), payload={"document_id": document_id})
                      for i, v in zip(ids[start : start + step], vectors[start : start + step])]
            with self._use() as client:
                client.upsert(PREFIX + name, points, wait=True)

    def count(self, name: str, document_ids) -> int:
        with self._use() as client:
            if not document_ids or not self._exists(client, name):
                return 0
            return client.count(PREFIX + name, count_filter=_in(document_ids), exact=True).count

    def search(self, name: str, vector: np.ndarray, document_ids, limit: int, above: float = 0.0) -> dict[int, float]:
        """Return {passage id: similarity}, best first."""
        query = [vector.tolist()] if name == SENTENCES else vector.tolist()
        with self._use() as client:
            points = client.query_points(PREFIX + name, query=query, query_filter=_in(document_ids), limit=limit,
                                         score_threshold=above, with_payload=False).points
        return {p.id: p.score for p in points}

    def closest_sentence(self, vector: np.ndarray, ids: list[int]) -> dict[int, float]:
        """How close the best sentence of these passages is, for passages the search did not return."""
        if not ids:
            return {}
        with self._use() as client:
            points = client.retrieve(PREFIX + SENTENCES, ids, with_payload=False, with_vectors=True)
        return {p.id: float((np.asarray(p.vector, dtype=np.float32) @ vector).max()) for p in points}

    def delete(self, document_id: str):
        with self._use() as client:
            for collection in client.get_collections().collections:
                if collection.name.startswith(PREFIX):
                    client.delete(collection.name, q.FilterSelector(filter=_in([document_id])), wait=True)

    def close(self):
        self._client.close()
