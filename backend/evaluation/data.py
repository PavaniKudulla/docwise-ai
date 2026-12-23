"""Test questions from SQuAD 2.0, a public dataset (CC BY-SA 4.0) of articles, questions and answers.

The first 20 articles are for tuning. The other 15 are kept apart and used only for scoring,
so the results show how the app does on documents it was never tuned on.
"""
import json
import random
import re
from dataclasses import dataclass

import httpx

from app.config import BACKEND_DIR

URL = "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/dev-v2.0.json"
FILE = BACKEND_DIR / "data" / "squad.json"
TUNING = 20


@dataclass
class Item:
    question: str
    answers: list[str]
    evidence: list[str]  # each answer with a few letters around it, so a passage must hold the real sentence


@dataclass
class TestSet:
    document: str
    normal: list[Item]
    trick: list[Item]  # uses words from the document, but the answer is not in it
    unrelated: list[Item]  # about articles that are not in the document


def flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def holds_answer(item: Item, passage: str) -> bool:
    passage = flat(passage)
    return any(e in passage for e in item.evidence)


def articles(group: str) -> list[dict]:
    if not FILE.exists():
        print("Downloading the test questions (4 MB)...")
        FILE.parent.mkdir(exist_ok=True)
        FILE.write_bytes(httpx.get(URL, timeout=60, follow_redirects=True).raise_for_status().content)
    data = json.loads(FILE.read_text(encoding="utf-8"))["data"]
    return data[:TUNING] if group == "tuning" else data[TUNING:]


def _items(group: list[dict], trick: bool) -> list[Item]:
    found = []
    for article in group:
        for paragraph in article["paragraphs"]:
            text = paragraph["context"]
            for q in paragraph["qas"]:
                if q["is_impossible"] == trick:
                    places = [(a["answer_start"], a["answer_start"] + len(a["text"])) for a in q["answers"]]
                    found.append(Item(q["question"], [a["text"] for a in q["answers"]],
                                      [flat(text[max(0, start - 15) : end + 15]).strip() for start, end in places]))
    return found


def make_set(inside: list[dict], outside: list[dict], questions: int, seed: int = 1) -> TestSet:
    document = "\n\n".join(
        f"# {a['title'].replace('_', ' ')}\n" + "\n\n".join(p["context"] for p in a["paragraphs"]) for a in inside)

    def pick(items):
        return random.Random(seed).sample(items, min(questions, len(items)))
    return TestSet(document, pick(_items(inside, False)), pick(_items(inside, True)), pick(_items(outside, False)))


def large_and_small(group: str, questions: int) -> dict[str, list[TestSet]]:
    """The same questions asked two ways: all articles in one long document, or each article alone."""
    inside = articles(group)
    outside = articles("scoring" if group == "tuning" else "tuning")
    each = max(questions // len(inside), 1)
    return {"One long document": [make_set(inside, outside, questions)],
            "Short documents": [make_set([a], outside, each, seed=n) for n, a in enumerate(inside)]}
