"""Measures the quality of AI answers. Needs the LLM settings in .env.

    python -m evaluation.answers --questions 20

The metrics follow the ideas of the Ragas project. An AI model is the judge, so treat
the scores as estimates and read some answers yourself. Uses about 4 calls per question.
"""
import argparse
import json
import os
import re
import statistics
import tempfile
import time
from pathlib import Path

from app import ai
from app.config import Settings
from app.retrieval import searchable
from app.service import ChatService
from app.store import Store

from .data import articles, make_set

SUPPORT_PROMPT = """Judge an answer against its passages. Reply with JSON only:
{"claims": [{"claim": "...", "supported": true}], "questions": ["...", "...", "..."]}
claims: split the answer into single facts. supported is true only if the passages state that fact.
questions: write 3 questions that this answer would fully answer, without looking at any original question."""
REFERENCE_PROMPT = """Compare a RAG result with the reference answer. Reply with JSON only:
{"useful": [true, false], "reference_in_passages": true, "correct": true}
useful: one value per passage, in order. True if it helps to answer the question.
reference_in_passages: true if the passages contain the reference answer.
correct: true if the answer means the same as the reference answer."""


def judge(settings: Settings, prompt: str, data: dict) -> dict:
    reply = ai.chat(settings, [{"role": "system", "content": prompt},
                               {"role": "user", "content": json.dumps(data, ensure_ascii=False)}],
                    model=os.getenv("JUDGE_MODEL", "").strip(), retries=4)
    return json.loads(re.search(r"\{.*\}", reply, re.S)[0])


def ask_index(service, index, question):
    """Return the result and the passages the AI has read."""
    found, info = service.find(index, question)
    context = service.context(index, found)
    return service.answer(question, found, info["confident"], retries=4, context=context), context


def context_precision(useful: list[bool]) -> float:
    """1.0 when all useful passages come before the useless ones."""
    hits, total = 0, 0.0
    for place, good in enumerate(useful, 1):
        if good:
            hits += 1
            total += hits / place
    return total / hits if hits else 0.0


def score(service: ChatService, question: str, references: list[str], found: list[dict], answer: str) -> dict:
    passages = [searchable(c) for c in found]
    support = judge(service.settings, SUPPORT_PROMPT, {"passages": passages, "answer": answer})
    compared = judge(service.settings, REFERENCE_PROMPT, {
        "question": question, "reference_answer": references[0], "passages": passages, "answer": answer})
    result = {
        "Faithfulness": statistics.mean(bool(c["supported"]) for c in support["claims"]),
        "Context precision": context_precision(compared["useful"][: len(passages)]),
        "Context recall": float(compared["reference_in_passages"]),
        "Answer correctness": float(compared["correct"]),
    }
    if service.models.ready("embed"):
        vectors = service.models.embed_texts([question, *support["questions"]])
        result["Answer relevance"] = float((vectors[1:] @ vectors[0]).mean())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--articles", type=int, default=10)
    parser.add_argument("--questions", type=int, default=20)
    args = parser.parse_args()
    settings = Settings(ai_answers_per_day=10**6, qdrant_url="", qdrant_path=":memory:")
    if not settings.has_llm:
        raise SystemExit("Fill in LLM_BASE_URL, LLM_API_KEY and LLM_MODEL in backend/.env first.")
    test = make_set(articles("scoring")[: args.articles], [], args.questions)
    document = test.document
    normal, trick = [(i.question, i.answers) for i in test.normal], [(i.question, i.answers) for i in test.trick]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        settings.db_path = str(Path(folder) / "test.db")
        service = ChatService(settings, Store(settings.db_path))
        service.models.warm_up()
        document_id = service.add_document("test", "test.txt", document.encode())
        service.wait()
        index = service.index_for("test", [document_id])

        scores, times, unanswered, quotes, skipped = {}, [], 0, 0, 0
        for number, (question, references) in enumerate(normal, 1):
            print(f"\rScoring answer {number}/{len(normal)}", end="", flush=True)
            started = time.perf_counter()
            result, found = ask_index(service, index, question)
            times.append(time.perf_counter() - started)
            if not result["found"]:
                unanswered += 1
                continue
            quotes += result["mode"] == "quote"
            try:
                for name, value in score(service, question, references, found, result["answer"]).items():
                    scores.setdefault(name, []).append(value)
            except (ai.AIError, ValueError, KeyError, TypeError, statistics.StatisticsError):
                skipped += 1
        invented = quoted_tricks = 0
        for number, (question, _) in enumerate(trick, 1):
            print(f"\rAsking trick question {number}/{len(trick)}", end="", flush=True)
            result, _ = ask_index(service, index, question)
            invented += result["found"] and result["mode"] == "ai"
            quoted_tricks += result["mode"] == "quote"

    print("\n\nScores for answered questions (0 to 1, higher is better)")
    for name, values in scores.items():
        print(f"  {name:20}{statistics.mean(values):.2f}   from {len(values)} answers")
    print(f"\nNot answered although an answer exists: {unanswered}/{len(normal)}")
    print(f"Answered a trick question that has no answer: {invented}/{len(trick)}  (hallucination risk, lower is better)")
    print(f"Median time for a checked AI answer: {statistics.median(times):.1f} s")
    if quotes or quoted_tricks:
        print(f"Quotes shown instead of an AI answer: {quotes + quoted_tricks}. Check your key, model and usage limits.")
    if skipped:
        print(f"Answers the judge could not score: {skipped}")


if __name__ == "__main__":
    main()
