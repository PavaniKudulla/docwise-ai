"""Measures search quality and speed on articles that were not used for tuning. No AI key needed.

    python -m evaluation.retrieval            the built-in light models
    python -m evaluation.retrieval --full     also the larger models (downloads about 150 MB)
"""
import argparse
import statistics
import tempfile
import time
from pathlib import Path

from app.config import Settings
from app.service import ChatService
from app.store import Store

from .data import holds_answer, large_and_small


def percent(values) -> float:
    return 100 * statistics.mean(values) if values else 0.0


def measure(service, index, test, method) -> dict:
    result = {"places": [], "quotes": [], "times": [], "for_ai": []}
    for item in test.normal:
        started = time.perf_counter()
        found, info = service.find(index, item.question, method)
        result["times"].append((time.perf_counter() - started) * 1000)
        place = next((n for n, c in enumerate(found, 1) if holds_answer(item, c["text"])), 0)
        result["for_ai"].append(place > 0)
        result["places"].append(place if info["confident"] else 0)
        quote = service._source(found[0], item.question)["highlight"] if info["confident"] else ""
        result["quotes"].append(any(a in quote for a in item.answers))
    for kind in ("unrelated", "trick"):
        result[kind] = [not service.find(index, item.question, method)[1]["confident"] for item in getattr(test, kind)]
    return result


def tune_limit(service, sets):
    """Choose MIN_RERANK for the full models using the tuning articles."""
    yes, no = [], []
    for test, index in sets:
        yes += [service.find(index, i.question, "full")[1]["best_score"] for i in test.normal]
        no += [service.find(index, i.question, "full")[1]["best_score"] for i in test.unrelated]
    yes, no = [x if x is not None else -99 for x in yes], [x if x is not None else -99 for x in no]
    return max((x / 2 for x in range(-22, 21)),
               key=lambda limit: percent([x >= limit for x in yes]) + percent([x < limit for x in no]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--questions", type=int, default=600)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        settings = Settings(db_path=str(Path(folder) / "test.db"), llm_api_key="",
                            qdrant_url="", qdrant_path=":memory:",
                            search_models="full" if args.full else "light")
        service = ChatService(settings, Store(settings.db_path))
        service.models.warm_up()
        methods = ["keywords", "light"]
        if args.full:
            if service.models.ready("embed") and service.models.ready("rerank"):
                methods.append("full")
            else:
                print("The full models could not be loaded, so only the light ones are measured.")

        def add(test):
            document_id = service.add_document("test", "test.txt", test.document.encode())
            service.wait()
            return test, service.index_for("test", [document_id])

        if "full" in methods:
            settings.min_rerank = tune_limit(service, [add(t) for t in large_and_small("tuning", 100)["One long document"]])
            print(f"Suggested MIN_RERANK for .env: {settings.min_rerank}")

        for title, sets in large_and_small("scoring", args.questions).items():
            started = time.perf_counter()
            ready = [add(test) for test in sets]
            seconds = time.perf_counter() - started
            words = sum(len(t.document.split()) for t in sets)
            print(f"\n{title}: {words:,} words, {sum(len(i.chunks) for _, i in ready):,} passages, added in {seconds:.1f} s")
            print(f"{'Method':10}{'For AI':>8}{'Hit@1':>7}{'Hit@4':>7}{'MRR@4':>7}{'Quote right':>13}{'Refuses unrelated':>19}"
                  f"{'Refuses trick':>15}{'Median ms':>11}{'95% ms':>8}")
            for method in methods:
                rows = [measure(service, index, test, method) for test, index in ready]
                every = {key: [x for row in rows for x in row[key]] for key in rows[0]}
                places, times = every["places"], sorted(every["times"])
                print(f"{method:10}{percent(every['for_ai']):7.1f}%{percent([p == 1 for p in places]):6.1f}%{percent([p > 0 for p in places]):6.1f}%"
                      f"{statistics.mean(1 / p if p else 0 for p in places):7.2f}{percent(every['quotes']):12.1f}%"
                      f"{percent(every['unrelated']):18.1f}%{percent(every['trick']):14.1f}%"
                      f"{statistics.median(times):11.1f}{times[int(len(times) * 0.95)]:8.1f}")
        print("\nFor AI: the right passage is one of the 4 sent to the AI. This matters most when AI is on."
              "\nThe other scores are for quote mode, where a wrong 'not found' counts as a miss.")


if __name__ == "__main__":
    main()
