"""Connects the RAG steps: read, clean, cut, embed, search, rerank, answer, check."""
import io
import logging
import re
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from datetime import date

import numpy as np

from . import ai
from .chunking import chunk_text, split_sentences
from .config import Settings
from .light import LightReranker
from .models import LocalModels, ModelUnavailable
from .overview import is_overview, may_be_overview, named_documents, outline, sections
from .parsing import Segment, UnreadableFile, open_picture, read_file
from .retrieval import KeywordIndex, SearchIndex, best, merge, searchable, tokens
from .store import Store
from .vectors import PICTURES, SENTENCES, VectorStore, VectorsUnavailable, passages_of

log = logging.getLogger(__name__)
STEPS = ("understand_ms", "search_ms", "rerank_ms", "answer_ms", "check_ms")


def numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in re.findall(r"\d+(?:[.,]\d+)*", text)}


def labelled(chunk: dict) -> str:
    """The passage with its file and page, so the AI knows where it comes from."""
    return f"({', '.join(x for x in (chunk['document'], chunk['place']) if x)})\n{searchable(chunk)}"


class ChatService:
    def __init__(self, settings: Settings, store: Store, models: LocalModels | None = None):
        self.settings, self.store = settings, store
        self.models = models or LocalModels(settings)
        self.vectors = VectorStore(settings)
        self.light = LightReranker(self.models.embed_light)
        self.progress: dict[str, int] = {}
        self._worker = ThreadPoolExecutor(max_workers=1)  # one file at a time keeps slow computers usable
        self._summary_worker = ThreadPoolExecutor(max_workers=1)  # separate, so summaries never delay an upload
        self._summary_jobs: dict[str, Future] = {}
        self._summary_problems: dict[str, str] = {}  # why the last try failed
        self._stopping = False
        self._indexes: OrderedDict[tuple, SearchIndex] = OrderedDict()
        self._lock = threading.Lock()
        self._used_today = (date.today(), 0)

    def start(self):
        """Load the models in the background, then add embeddings that are missing in Qdrant."""
        self._worker.submit(self._prepare)

    def wait(self):
        """Wait until all uploads so far are finished."""
        self._worker.submit(lambda: None).result()
        self._summary_worker.submit(lambda: None).result()

    def stop(self):
        self._stopping = True
        self._worker.shutdown()
        self._summary_worker.shutdown(cancel_futures=True)
        self.vectors.close()

    def _prepare(self):
        self.models.warm_up()
        try:
            for document_id in self.store.ready_documents():
                self._add_missing(document_id)
        except VectorsUnavailable as error:
            log.warning("Embeddings could not be checked: %s", error)
        except Exception:
            log.exception("Embeddings could not be checked")
        with self._lock:
            self._indexes.clear()

    def _add_missing(self, document_id: str):
        """Everything can be made again from SQLite: after an update, a new model or a move to another Qdrant."""
        chunks = self.store.chunks([document_id])
        self._embed(document_id, [c for c in chunks if c["text"]], only_missing=True)
        first = {c["picture_id"]: c["id"] for c in reversed(chunks) if c["picture_id"]}
        if self.vectors.count(PICTURES, [document_id]) < len(first):
            stored = self.store.pictures_of(document_id)
            vectors = self._embed_pictures([open_picture(stored[p]) for p in first])
            if vectors and vectors[0] is not None:
                self.vectors.add(PICTURES, document_id, list(first.values()), vectors)

    def delete(self, workspace: str, document_id: str) -> bool:
        if not self.store.delete(workspace, document_id):
            return False
        try:
            self.vectors.delete(document_id)
        except VectorsUnavailable as error:
            log.warning("The embeddings of a removed document are still in Qdrant: %s", error)
        return True

    # Adding documents ----------------------------------------------------------
    def add_document(self, workspace: str, name: str, data: bytes) -> str:
        document_id = self.store.create(workspace, name)
        self.progress[document_id] = 0
        self._worker.submit(self._process, document_id, name, data)
        return document_id

    def _process(self, document_id: str, name: str, data: bytes):
        try:
            segments = read_file(name, data, self.models.transcribe)
            chunks, pictures = self._make_chunks(segments)
            if not chunks:
                raise UnreadableFile("No text or usable pictures were found in this file.")
            if len(chunks) > self.settings.max_chunks_per_document:
                raise UnreadableFile("This document is too long. Split it into smaller files.")
            ids = self.store.add_chunks(document_id, chunks, pictures)
            chunks = [{**c, "id": i} for c, i in zip(chunks, ids)]
            self._embed(document_id, chunks)
            with_picture = [c for c in chunks if c["picture_vector"] is not None]
            self.vectors.add(PICTURES, document_id, [c["id"] for c in with_picture], [c["picture_vector"] for c in with_picture])
            if not self.store.set_ready(document_id):
                self.vectors.delete(document_id)  # removed by the user while it was being read
            elif self.settings.has_llm:
                self._start_summary(document_id)
        except UnreadableFile as error:
            self.store.fail(document_id, str(error))
        except ModelUnavailable:
            self.store.fail(document_id, "The model for this file type could not be loaded. Check your internet and restart.")
        except VectorsUnavailable as error:
            log.warning("%s", error)
            self.store.fail(document_id, "The vector database could not be reached. Check Qdrant and upload the file again.")
        except Exception:
            log.exception("Could not process a document")
            self.store.fail(document_id, "This file could not be processed.")
        finally:
            self.progress.pop(document_id, None)

    def _make_chunks(self, segments: list[Segment]) -> tuple[list[dict], dict[str, bytes]]:
        chunks, pictures, seen = [], {}, set()
        with_pictures = [s for s in segments if s.picture is not None]
        vectors = self._embed_pictures([s.picture for s in with_pictures])
        vector_of = {id(s): v for s, v in zip(with_pictures, vectors)}

        for segment in segments:
            text, picture_id, picture_vector = segment.text, None, vector_of.get(id(segment))
            if segment.picture is not None:
                picture_id, jpeg = uuid.uuid4().hex, self._to_jpeg(segment.picture)
                text = self._read_picture(segment.picture, jpeg)
                pictures[picture_id] = jpeg
            passages = chunk_text(text) or ([("", "")] if picture_id else [])
            for heading, passage in passages:
                key = (heading, passage)
                if passage and key in seen and not picture_id:
                    continue  # the same passage twice would push out other results
                seen.add(key)
                chunks.append({"place": segment.place, "heading": heading, "text": passage,
                               "picture_id": picture_id, "picture_vector": picture_vector})
                picture_vector = None  # store it once per picture
        return chunks, pictures

    def _embed(self, document_id: str, chunks: list[dict], step: int = 256, only_missing: bool = False):
        """Save the embeddings of these passages in Qdrant."""
        with_text = [c for c in chunks if c["text"]]
        ids = [c["id"] for c in with_text]

        def needed(name):
            return with_text and not (only_missing and self.vectors.count(name, [document_id]) >= len(with_text))

        if needed(SENTENCES):
            sentences = [split_sentences(c["text"]) for c in with_text]
            vectors = self.models.embed_light([s for group in sentences for s in group])
            ends = np.cumsum([len(group) for group in sentences])
            self.vectors.add(SENTENCES, document_id, ids, np.split(vectors, ends[:-1]))
        passages = passages_of(self.settings.embed_model)
        if self.settings.search_models != "full" or not needed(passages):
            return
        try:
            for start in range(0, len(with_text), step):
                part = with_text[start : start + step]
                self.vectors.add(passages, document_id, ids[start : start + step],
                                 list(self.models.embed_texts([searchable(c) for c in part])))
                self.progress[document_id] = int(100 * (start + len(part)) / len(with_text))
        except ModelUnavailable:
            pass  # the built-in model still works; these are added after a restart
        finally:
            if only_missing:
                self.progress.pop(document_id, None)

    def _embed_pictures(self, images: list) -> list:
        try:
            return list(self.models.embed_pictures(images)) if images else []
        except ModelUnavailable:
            return [None] * len(images)

    def _read_picture(self, picture, jpeg: bytes) -> str:
        parts = []
        if self.settings.has_llm and self.settings.vision_model:
            try:
                parts.append(ai.describe_picture(self.settings, jpeg))
            except ai.AIError as error:
                log.warning("Picture was not described: %s", error)
        parts.append(self.models.read_picture(picture))
        return "\n".join(p for p in parts if p)

    @staticmethod
    def _to_jpeg(picture) -> bytes:
        small, out = picture.copy(), io.BytesIO()
        small.thumbnail((1400, 1400))
        small.save(out, "JPEG", quality=82)
        return out.getvalue()

    # Summaries -----------------------------------------------------------------
    def _start_summary(self, document_id: str) -> Future:
        """Summarize in the background. A second request for the same document gets the same job."""
        with self._lock:
            if document_id not in self._summary_jobs:
                self._summary_jobs[document_id] = self._summary_worker.submit(self._summarize, document_id)
            return self._summary_jobs[document_id]

    def _summarize(self, document_id: str) -> str:
        try:
            chunks = self.store.chunks([document_id])
            parts, sampled = sections(chunks)
            if not parts:
                return ""
            if len(parts) > 1:
                notes = []
                for part in parts:
                    if self._stopping:
                        return ""
                    notes.append(ai.summarize(self.settings, part, final=False))
                parts = notes
            text = ai.summarize(self.settings, "\n\n".join(parts), final=True)
            # A sentence with a number that is not in the document was made up, so leave it out.
            known = numbers(" ".join(searchable(c) for c in chunks))
            summary = " ".join(s for s in split_sentences(text) if numbers(s) <= known)
            if summary and sampled:
                summary += " (This is a long document. The summary is based on parts taken from all through it.)"
            if summary:
                self.store.save_summary(document_id, summary)
                self._summary_problems.pop(document_id, None)
            return summary
        except ai.AIError as error:
            log.warning("Document was not summarized: %s", error)
            self._summary_problems[document_id] = str(error)
            return ""
        except Exception:
            log.exception("Document was not summarized")
            return ""
        finally:
            with self._lock:
                self._summary_jobs.pop(document_id, None)

    def _summary_of(self, document_id: str) -> str:
        """The saved summary. Made now if it is missing, for example for documents from before AI was turned on."""
        summary = self.store.summary(document_id)
        if not summary and self.settings.has_llm and self._take_ai_turn():
            try:
                summary = self._start_summary(document_id).result()
            except (CancelledError, RuntimeError):
                pass  # the app is closing
        return summary

    def overview(self, workspace: str, question: str, index: SearchIndex) -> dict:
        """Answer "What is this document about?" from summaries, or from the headings without an AI."""
        documents = [d for d in self.store.documents(workspace) if d["id"] in index.document_ids]
        documents, texts, mode, problem = named_documents(question, documents), [], "summary", ""
        for document in documents:
            text = self._summary_of(document["id"])
            if not text:
                problem = problem or self._summary_problems.get(document["id"], "")
                text, mode = outline([c for c in index.by_id.values() if c["document_id"] == document["id"]]), "outline"
            texts.append(f"{document['name']}\n{text}" if len(documents) > 1 else text)
        return {"found": True, "mode": mode, "answer": "\n\n".join(texts), "sources": [], "checked": None, "problem": problem, "closest": None}

    # Searching -----------------------------------------------------------------
    def index_for(self, workspace: str, document_ids: list[str]) -> SearchIndex:
        allowed = {d["id"] for d in self.store.documents(workspace) if d["status"] == "ready"}
        key = tuple(sorted(allowed & set(document_ids)))
        with self._lock:
            if key in self._indexes:
                self._indexes.move_to_end(key)
                return self._indexes[key]
        index = self._build_index(key)
        with self._lock:
            self._indexes[key] = index
            while len(self._indexes) > 8:
                self._indexes.popitem(last=False)
        return index

    def _build_index(self, document_ids: tuple) -> SearchIndex:
        chunks = self.store.chunks(document_ids) if document_ids else []
        with_text, has = sum(bool(c["text"]) for c in chunks), set()
        try:
            if with_text:
                has = {name for name in (SENTENCES, passages_of(self.settings.embed_model))
                       if self.vectors.count(name, document_ids) >= with_text}
            if any(c["picture_id"] for c in chunks) and self.vectors.count(PICTURES, document_ids):
                has.add(PICTURES)
        except VectorsUnavailable as error:
            log.warning("Searching with keywords only: %s", error)
        return SearchIndex(chunks, document_ids, has)

    def light_candidates(self, index: SearchIndex, question: str, scores) -> tuple[list[int], dict[int, float]]:
        """Merge keywords with the built-in embeddings. Also return how close each candidate's best sentence is."""
        vector = self.models.embed_light([question])[0]
        near = self.vectors.search(SENTENCES, vector, index.document_ids, 30)
        found = merge([best(scores, 30), index.positions(near)], self.settings.candidates)
        ids = [index.chunks[i]["id"] for i in found]
        near |= self.vectors.closest_sentence(vector, [i for i in ids if i not in near])
        return found, {i: near[chunk_id] for i, chunk_id in zip(found, ids)}

    def find(self, index: SearchIndex, question: str, method: str = "") -> tuple[list[dict], dict]:
        """Return the best passages. info["confident"] tells whether they are likely to hold the answer.

        method is "full", "light" or "keywords". By default, the best one available is used.
        """
        s, times, started = self.settings, {"search_ms": 0.0, "rerank_ms": 0.0, "best_score": None, "confident": False}, time.perf_counter()
        if not index.chunks or not tokens(question):
            return [], times
        if not method:
            passages = passages_of(s.embed_model) in index.has
            ready = self.models.ready("embed") and self.models.ready("rerank") and passages
            method = "full" if ready else "light" if SENTENCES in index.has else "keywords"
        scores, coverage = index.keywords.search(question)
        try:
            if method == "full":
                near = self.vectors.search(passages_of(s.embed_model), self.models.embed_question(question), index.document_ids, 30)
                found = merge([best(scores, 30), index.positions(near)], s.candidates)
            elif method == "light":
                found, closest = self.light_candidates(index, question, scores)
        except VectorsUnavailable as error:
            log.warning("Searching with keywords only: %s", error)
            method = "keywords"
        if method == "keywords":
            found = merge([best(scores, 30)], s.candidates)
        times["search_ms"] = (time.perf_counter() - started) * 1000
        if not found:
            return [], times

        started = time.perf_counter()
        if method == "keywords":
            points, limit = [coverage[i] for i in found], 0.45
        elif method == "full":
            points, limit = self.models.rerank(question, [index.texts[i] for i in found]), s.min_rerank
        else:
            signals = self.light.signals(question, index, found, scores, coverage, closest)
            points, limit = self.light.score(signals), self.light.limit
        order = range(len(found)) if method == "keywords" else sorted(range(len(found)), key=lambda n: -points[n])
        times["rerank_ms"] = (time.perf_counter() - started) * 1000
        times["best_score"] = float(max(points))
        times["confident"] = times["best_score"] >= limit
        return [index.chunks[found[n]] for n in list(order)[: s.top_k]], times

    def find_pictures(self, index: SearchIndex, question: str) -> list[dict]:
        if PICTURES not in index.has:
            return []
        try:
            near = self.vectors.search(PICTURES, self.models.embed_picture_question(question), index.document_ids, 3,
                                       self.settings.min_image_similarity)
        except (ModelUnavailable, VectorsUnavailable):
            return []
        return [{"id": c["picture_id"], "document": c["document"], "place": c["place"]}
                for c in (index.by_id[i] for i in near if i in index.by_id)]

    # Answering -----------------------------------------------------------------
    def ask(self, workspace: str, question: str, document_ids: list[str], history: list[dict] = (),
            tell: Callable[[str, str], None] | None = None) -> dict:
        """tell(kind, text) is called while working: "step" for what happens now, "text" for new words of the answer."""
        say = tell or (lambda kind, text: None)
        index, times, started = self.index_for(workspace, document_ids), {}, time.perf_counter()
        overview, full_question, use_ai = is_overview(question), question, False
        if index.by_id and not overview:
            use_ai = self.settings.has_llm and self._take_ai_turn()
            if use_ai and (history or may_be_overview(question)):
                say("step", "Understanding your question…")
                overview, full_question = self._understand(question, history)
        times["understand_ms"] = (time.perf_counter() - started) * 1000

        if overview and index.by_id:
            say("step", "Looking at the whole document…")
            started = time.perf_counter()
            result, pictures = self.overview(workspace, full_question, index), []
            times["answer_ms"] = (time.perf_counter() - started) * 1000
        else:
            say("step", "Searching your documents…")
            found, info = self.find(index, full_question)
            times |= info
            if use_ai and not found and self.reads_everything(index):
                found = index.chunks[:1]  # the AI reads the whole document, so it can still answer
            result = self.answer(full_question, found, info["confident"], use_ai=use_ai, times=times, tell=tell,
                                 context=self.context(index, found))
            if result["mode"] == "ai" and not result["found"] and not self.reads_everything(index):
                say("step", "Searching again with other words…")
                wider = self.look_again(index, full_question, found)
                if wider:
                    result = self.answer(full_question, wider, info["confident"], use_ai=self._take_ai_turn(), times=times,
                                         tell=tell, context=self.context(index, wider))
            pictures = self.find_pictures(index, full_question)
        timings = {step: round(times.get(step, 0.0), 1) for step in STEPS}
        log.info("Time per step: %s", timings)
        return {**result, "pictures": pictures, "timings": timings,
                "searched": full_question if full_question != question else ""}

    def reads_everything(self, index: SearchIndex) -> bool:
        return sum(map(len, index.texts)) <= self.settings.whole_chars

    def look_again(self, index: SearchIndex, question: str, found: list[dict]) -> list[dict]:
        """A wider search in other words, for when the AI did not find the answer in the first passages."""
        try:
            searches = ai.other_words(self.settings, question)
        except ai.AIError as error:
            log.warning("No other words for the question: %s", error)
            return []
        rankings = [[c["id"] for c in self.find(index, text)[0]] for text in searches]
        more = [index.by_id[i] for i in merge(rankings, 3 * self.settings.top_k)]
        known = {c["id"] for c in found}
        return found + more if any(c["id"] not in known for c in more) else []

    def context(self, index: SearchIndex, found: list[dict]) -> list[dict]:
        """What the AI reads: everything when the documents are short, else the sections of the found passages.

        A search can miss a passage. With a short document there is no need to take that risk.
        """
        if self.reads_everything(index):
            known = {c["id"] for c in found}
            found = found + [c for c in index.chunks if c["id"] not in known]  # the best matches first
        return index.with_sections(found, self.settings.neighbours, self.settings.section_chars)

    def _understand(self, question: str, history: list[dict]) -> tuple[bool, str]:
        try:
            overview, rewritten = ai.understand(self.settings, question, history)
        except ai.AIError as error:
            log.warning("Searching with the question as it was typed: %s", error)
            return False, question
        said = question + " ".join(f" {turn['question']} {turn['answer']}" for turn in history)
        # Do not trust a rewritten question that is empty, very long, or has a number nobody mentioned.
        if not rewritten or len(rewritten) > 600 or not numbers(rewritten) <= numbers(said):
            rewritten = question
        return overview, rewritten

    def answer(self, question: str, found: list[dict], confident: bool, retries: int = 1, use_ai: bool = True,
               context: list[dict] | None = None, times: dict | None = None,
               tell: Callable[[str, str], None] | None = None) -> dict:
        """context: the found passages with their neighbours, for the AI. Quotes come from the passages alone."""
        times, problem = {} if times is None else times, ""
        if not found:
            return self._no_answer("search")
        # With an AI, every question goes to it with the best passages. It is better than a fixed
        # limit at telling whether they answer the question. Without one, the limit decides.
        if self.settings.has_llm and use_ai:
            try:
                result = self._ai_answer(question, context or found, retries, times, tell)
                if result:
                    return result
                log.warning("The sources do not support the AI answer. Showing a quote instead.")
                problem = "its answer had something that is not in the documents"
            except ai.AIError as error:
                log.warning("Falling back to quotes: %s", error)
                problem = str(error)
        elif self.settings.has_llm:
            problem = "the daily limit in AI_ANSWERS_PER_DAY is reached"
        source = self._source(found[0], question)
        if not confident:
            return {**self._no_answer("search"), "problem": problem, "closest": source}
        return {"found": True, "mode": "quote", "answer": f"{source['highlight']} [1]", "sources": [source],
                "checked": None, "problem": problem, "closest": None}

    @staticmethod
    def _no_answer(mode: str) -> dict:
        return {"found": False, "mode": mode, "answer": "", "sources": [], "checked": None, "problem": "", "closest": None}

    def _take_ai_turn(self) -> bool:
        with self._lock:
            day, used = self._used_today
            used = used if day == date.today() else 0
            if used >= self.settings.ai_answers_per_day:
                return False
            self._used_today = (date.today(), used + 1)
            return True

    def _ai_answer(self, question: str, found: list[dict], retries: int, times: dict, tell) -> dict | None:
        started, on_text = time.perf_counter(), None
        if tell:
            tell("step", "Writing the answer…")
            on_text = lambda text: tell("text", text)  # noqa: E731
        try:
            answer = ai.write_answer(self.settings, question, [labelled(c) for c in found], retries, on_text)
        finally:
            times["answer_ms"] = (time.perf_counter() - started) * 1000
        # Some models write "[1, 2]" for "[1][2]".
        answer = re.sub(r"\[(\d+(?:\s*[,;]\s*\d+)+)\]", lambda m: "".join(f"[{n}]" for n in re.findall(r"\d+", m[1])), answer)
        # Keep only citations that point at a passage we really sent.
        answer = re.sub(r"\s*\[(\d+)\]", lambda m: m[0] if 1 <= int(m[1]) <= len(found) else "", answer)
        cited = list(dict.fromkeys(int(n) for n in re.findall(r"\[(\d+)\]", answer)))
        if ai.NOT_FOUND in answer or not cited:
            return self._no_answer("ai")
        # A number that is not in a cited passage or the question was calculated or made up.
        # Only the second check can tell, so without that check such an answer is not shown.
        evidence = question + " ".join(labelled(found[n - 1]) for n in cited)
        plain = re.sub(r"\[\d+\]|^\s*\d+[.)]\s", "", answer, flags=re.M)  # without sources and list numbers
        new_numbers = not numbers(plain) <= numbers(evidence)
        checked = None
        if self.settings.check_answers != "off":
            if tell:
                tell("step", "Checking the answer against its sources…")
            started = time.perf_counter()
            try:
                checked = ai.is_supported(self.settings, question, {n: labelled(found[n - 1]) for n in cited}, answer, retries)
            except ai.AIError as error:
                log.warning("The answer could not be checked: %s", error)
                checked = False
            else:
                if not checked:
                    return None
            finally:
                times["check_ms"] = (time.perf_counter() - started) * 1000
        if new_numbers and not checked:
            return None
        # Number the citations 1, 2, 3 in reading order.
        answer = re.sub(r"\[(\d+)\]", lambda m: f"[{cited.index(int(m[1])) + 1}]", answer)
        return {"found": True, "mode": "ai", "answer": answer,
                "sources": [self._source(found[n - 1], f"{question} {answer}") for n in cited],
                "checked": checked, "problem": "", "closest": None}

    def _source(self, chunk: dict, about: str) -> dict:
        """Describe a passage and pick the sentence in it that best supports the answer."""
        sentences = split_sentences(chunk["text"])
        if self.models.ready("rerank"):
            scores = self.models.rerank(about, sentences)
        else:
            words, _ = KeywordIndex(sentences).search(about)
            vectors = self.models.embed_light([about, *sentences])
            scores = words / max(words.max(), 1e-9) + 2 * (vectors[1:] @ vectors[0])
        top = max(range(len(sentences)), key=lambda i: (scores[i], len(tokens(sentences[i]))))
        return {"document": chunk["document"], "place": chunk["place"], "heading": chunk["heading"],
                "text": chunk["text"], "highlight": sentences[top], "picture_id": chunk["picture_id"]}
