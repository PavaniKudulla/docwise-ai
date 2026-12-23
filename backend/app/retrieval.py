"""Step 4 of RAG: find the passages that can answer the question.

Keyword search finds exact words, names and codes. Embeddings find the same meaning
in different words. The two rankings are merged, then a reranker reads the best few
together with the question and puts them in the final order.
"""
import re
from collections import Counter, defaultdict

import numpy as np

from .chunking import split_sentences

STOPWORDS = set(
    "a an and any are as at be been but by can could did do does for from get had has have how i if in into is it "
    "its long many may me much must my no not of on or our should so some tell that the their them then there "
    "these they this to us was we were what when where which who why will with would you your about also".split()
)


def stem(word: str) -> str:
    """Very small stemmer, so 'returned' and 'returns' both match 'return'."""
    for ending, keep in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if word.endswith(ending) and not word.endswith("ss") and len(word) - len(ending) >= 3:
            word = word[: -len(ending)] + keep
            break
    return word[:-1] if word.endswith("e") and len(word) > 3 else word


def tokens(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]


class KeywordIndex:
    """BM25 with all scores worked out in advance, so a question only adds up a few arrays."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.size = len(texts)
        lengths = np.zeros(self.size, dtype=np.float32)
        found = defaultdict(lambda: ([], []))
        for i, text in enumerate(texts):
            words = tokens(text)
            lengths[i] = len(words)
            for word, count in Counter(words).items():
                found[word][0].append(i)
                found[word][1].append(count)
        norm = k1 * (1 - b + b * lengths / max(float(lengths.mean()) if self.size else 0, 1))
        self.postings = {}
        for word, (where, counts) in found.items():
            where, counts = np.array(where), np.array(counts, dtype=np.float32)
            self.postings[word] = (where, self._rarity(len(where)) * counts * (k1 + 1) / (counts + norm[where]))

    def _rarity(self, n: int) -> float:
        return float(np.log(1 + (self.size - n + 0.5) / (n + 0.5)))

    def rarity(self, word: str) -> float:
        return self._rarity(len(self.postings[word][0]) if word in self.postings else 0)

    def search(self, question: str) -> tuple[np.ndarray, np.ndarray]:
        """Return (score, coverage) per passage. Coverage is how much of the question it mentions, 0 to 1."""
        scores, covered, total = np.zeros(self.size), np.zeros(self.size), 0.0
        for word in set(tokens(question)):
            where, weights = self.postings.get(word, (np.array([], dtype=int), np.array([])))
            rarity = self._rarity(len(where))
            total += rarity
            scores[where] += weights
            covered[where] += rarity
        return scores, covered / total if total else covered


def best(scores: np.ndarray, limit: int, above: float = 0.0) -> list[int]:
    limit = min(limit, len(scores))
    if not limit:
        return []
    top = np.argpartition(-scores, limit - 1)[:limit]
    return [int(i) for i in top[np.argsort(-scores[top], kind="stable")] if scores[i] > above]


def merge(rankings: list[list[int]], limit: int) -> list[int]:
    """Reciprocal rank fusion: combine rankings without comparing their raw scores."""
    points = Counter()
    for ranking in rankings:
        for place, i in enumerate(ranking):
            points[i] += 1 / (60 + place)
    return [i for i, _ in points.most_common(limit)]


class SearchIndex:
    """The passages of a set of documents and their keyword index. Built once and kept in memory.

    The embeddings are in Qdrant. "has" says which collections hold a vector for every passage.
    """

    def __init__(self, chunks: list[dict], document_ids=(), has=frozenset()):
        self.chunks = [c for c in chunks if c["text"]]
        self.texts = [searchable(c) for c in self.chunks]
        self.keywords = KeywordIndex(self.texts)
        self.document_ids, self.has = document_ids, has
        self.by_id = {c["id"]: c for c in chunks}  # also pictures without text
        self.position = {c["id"]: i for i, c in enumerate(self.chunks)}
        self._sentence_words: dict[int, list[set[str]]] = {}

    def positions(self, ids) -> list[int]:
        return [self.position[i] for i in ids if i in self.position]

    def with_neighbours(self, found: list[dict], reach: int) -> list[dict]:
        """Add the text just before and after each passage, so the AI does not read it out of context.

        Text that is already in another passage is not added again.
        """
        used, result = {c["id"] for c in found}, []
        for chunk in found:
            group = [chunk]
            for step in (-1, 1):
                for distance in range(1, reach + 1):
                    i = self.position[chunk["id"]] + step * distance
                    near = self.chunks[i] if 0 <= i < len(self.chunks) else None
                    if near is None or near["id"] in used or any(
                            near[key] != chunk[key] for key in ("document_id", "heading", "picture_id")):
                        break
                    used.add(near["id"])
                    group.insert(0, near) if step < 0 else group.append(near)
            text = group[0]["text"]
            for before, after in zip(group, group[1:]):
                shared = split_sentences(before["text"])[-1]  # neighbours share one sentence, see chunking.py
                text += after["text"][len(shared):] if after["text"].startswith(shared) else "\n" + after["text"]
            first, last = group[0]["place"], group[-1]["place"]
            result.append({**chunk, "text": text, "place": first if first == last else f"{first} to {last}"})
        return result

    def with_sections(self, found: list[dict], reach: int, limit: int) -> list[dict]:
        """Replace each passage by its whole section (all text under the same heading), so the AI sees
        a complete table or list. In a section longer than limit, only add the neighbours."""
        result, done = [], set()
        for chunk in found:
            if chunk["id"] in done:
                continue
            same = lambda c: all(c[k] == chunk[k] for k in ("document_id", "heading", "picture_id"))  # noqa: E731
            first = last = self.position[chunk["id"]]
            while first > 0 and same(self.chunks[first - 1]):
                first -= 1
            while last + 1 < len(self.chunks) and same(self.chunks[last + 1]):
                last += 1
            section = self.chunks[first : last + 1]
            if chunk["heading"] and sum(len(c["text"]) for c in section) <= limit:
                done.update(c["id"] for c in section)
                result += self.with_neighbours([chunk], len(section))
            else:
                group = [c for c in found if c["id"] not in done and same(c)]
                done.update(c["id"] for c in group)
                result += self.with_neighbours(group, reach)
        return result

    def sentence_words(self, i: int) -> list[set[str]]:
        if i not in self._sentence_words:
            self._sentence_words[i] = [set(tokens(s)) for s in split_sentences(self.chunks[i]["text"])]
        return self._sentence_words[i]


def searchable(chunk: dict) -> str:
    return f"{chunk['heading']}\n{chunk['text']}" if chunk["heading"] else chunk["text"]
