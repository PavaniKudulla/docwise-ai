import io
import json
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from docx import Document
from fastapi.testclient import TestClient
from fpdf import FPDF
from openpyxl import Workbook
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation

from app import ai
from app.chunking import chunk_text, split_sentences
from app.cleaning import clean_pdf_pages, clean_text
from app.config import Settings
from app.main import create_app
from app.models import LocalModels, unit
from app.overview import MAX_SECTIONS, is_overview, may_be_overview, sections
from app.retrieval import SearchIndex, tokens
from app.store import Store
from app.vectors import SENTENCES, VectorsUnavailable, passages_of

ME, OTHER = {"X-Workspace": "a" * 32}, {"X-Workspace": "b" * 32}
LLM = dict(llm_base_url="http://ai", llm_api_key="k", llm_model="m")
CARD_QUESTION = "How long do refunds to cards take?"


class TestModels(LocalModels):
    """Real built-in embeddings and OCR. Stand-ins only for models that need a download."""

    __test__ = False

    def embed_pictures(self, pictures):  # knows red pictures from blue pictures
        return unit([np.asarray(p.resize((1, 1)), dtype=float).reshape(3) + 1 for p in pictures])

    def embed_picture_question(self, question):
        return unit([[1, 0, 0] if "red" in question else [0, 0, 1]])[0]

    def transcribe(self, data):
        return [(0, "Welcome to the meeting."), (84, "The launch date is the ninth of March.")]


class FullModels(TestModels):
    """Stand-ins for the larger embeddings and the neural reranker."""

    def warm_up(self):
        super().warm_up()
        self._loaded.update(embed=True, rerank=True)

    def embed_texts(self, texts):
        return self.embed_light(texts)

    def embed_question(self, question):
        return self.embed_light([question])[0]

    def rerank(self, question, texts):
        asked = set(tokens(question))
        return [10 * len(asked & set(tokens(t))) / max(len(asked), 1) - 5 for t in texts]


@pytest.fixture
def make_client(tmp_path):
    opened = []

    def make(models=TestModels, **options):
        base = dict(llm_base_url="", llm_api_key="", llm_model="", vision_model="", downloads="off",
                    min_rerank=-1.0, min_image_similarity=0.8,
                    qdrant_url="", qdrant_path=":memory:", db_path=str(tmp_path / "test.db"))
        settings = Settings(**{**base, **options})
        client = TestClient(create_app(settings, models(settings)))
        client.__enter__()
        opened.append(client)
        client.app.state.service.wait()
        return client

    yield make
    for client in opened:
        client.__exit__(None, None, None)


@pytest.fixture
def client(make_client):
    return make_client()


def documents(client, headers=ME):
    return client.get("/api/documents", headers=headers).json()


def ask(client, question, ids=None, headers=ME):
    ids = ids or [d["id"] for d in documents(client, headers)]
    response = client.post("/api/ask", json={"question": question, "document_ids": ids}, headers=headers)
    assert response.status_code == 200
    return response.json()


def upload(client, name, data, headers=ME):
    response = client.post("/api/documents", files={"file": (name, data)}, headers=headers)
    assert response.status_code == 201, response.text
    client.app.state.service.wait()
    return response.json()["id"]


def state(client, document_id):
    return next(d for d in documents(client) if d["id"] == document_id)


def saved(thing):
    out = io.BytesIO()
    thing.save(out)
    return out.getvalue()


def text_picture(text, size=(1000, 200)):
    picture = Image.new("RGB", size, "white")
    ImageDraw.Draw(picture).text((30, 60), text, fill="black", font=ImageFont.load_default(48))
    return picture


def png(picture):
    out = io.BytesIO()
    picture.save(out, "PNG")
    return out.getvalue()


# Answers ----------------------------------------------------------------------
def test_answers_with_the_right_source(client):
    result = ask(client, CARD_QUESTION)
    assert "5 to 7 working days" in result["answer"]
    assert result["sources"][0]["document"] == "returns-and-refunds.md"


def test_says_not_found_instead_of_guessing(client):
    assert ask(client, "Who won the cricket world cup?")["found"] is False


def test_unsure_match_is_shown_as_a_hint(client):
    result = ask(client, "My package never showed up, what happens?")
    assert result["found"] is False and result["answer"] == "" and result["closest"]["text"]


def test_ai_decides_when_the_search_is_unsure(make_client, monkeypatch):
    monkeypatch.setattr(ai, "chat", lambda *a, **k: "It comes back to us [1].")
    assert ask(make_client(**LLM), "My package never showed up, what happens?")["mode"] == "ai"


def test_embeddings_find_different_words(client):
    result = ask(client, "How fast do I get my money back on UPI?")
    assert result["found"] and result["sources"][0]["heading"] == "Refund timing"


def test_falls_back_to_the_built_in_model(make_client):
    client = make_client(search_models="full")  # the larger models cannot be downloaded here
    assert client.get("/api/status").json()["search"] == "light"
    assert "5 to 7" in ask(client, CARD_QUESTION)["answer"]


def test_full_models_and_upgrade_of_old_documents(make_client):
    make_client()  # its vectors are gone, so the second app must make them all again
    client = make_client(models=FullModels, search_models="full")
    service = client.app.state.service
    assert client.get("/api/status").json()["search"] == "full"
    ids = [d["id"] for d in documents(client)]
    assert service.index_for("a" * 32, ids).has == {SENTENCES, passages_of(service.settings.embed_model)}
    assert "5 to 7" in ask(client, CARD_QUESTION)["answer"]


def test_reply_always_has_the_same_shape(client):
    for question in (CARD_QUESTION, "Who won the cricket world cup?"):
        result = ask(client, question)
        assert set(result) == {"found", "mode", "answer", "sources", "closest", "pictures", "timings", "checked", "searched", "problem"}


# File types ---------------------------------------------------------------------
def test_pdf_with_page_number_and_clean_text(client):
    pdf = FPDF()
    facts = ["Welcome to the handbook.", "Employees receive 18 vacation days each year.",
             "Laptops are replaced after four years.", "Parking is free."]
    for number, fact in enumerate(facts, 1):
        pdf.add_page()
        pdf.set_font("Helvetica", size=12)
        for line in ("ACME Confidential", fact, f"Page {number} of 4"):
            pdf.cell(text=line, new_x="LMARGIN", new_y="NEXT")
    document_id = upload(client, "handbook.pdf", bytes(pdf.output()))
    result = ask(client, "How many vacation days do employees receive?", [document_id])
    assert result["sources"][0]["place"] == "Page 2"
    assert result["sources"][0]["text"] == facts[1]


AREAS = [["Area", "Meaning", "What can go wrong"], ["Parsing", "Reading the text", "Pages are missing."],
         ["Chunking", "Splitting the text", "Context is lost."], ["Search", "Finding passages", "Only one weak match."]]


def pdf_with_table():
    pdf = FPDF()
    pdf.add_page()

    def write(text, size, style=""):
        pdf.set_font("Helvetica", style, size)
        pdf.multi_cell(0, size / 2, text, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)

    write("Guide to better answers", 22, "B")
    write("1. Background", 15, "B")
    write("This guide explains how a small company can improve the answers of its assistant.", 10)
    write("2. Possible causes", 15, "B")
    pdf.set_font("Helvetica", size=10)
    with pdf.table() as table:
        for row in AREAS:
            table.row(row)
    write("These causes are not confirmed yet. " * 3, 10)
    pdf.add_page()
    write("The causes were collected by the support team during the spring of last year.", 10)
    write("3. Next steps", 15, "B")
    pdf.set_font("Helvetica", size=10)
    pdf.multi_cell(0, 6, "Only a box with text, and not a table.", border=1)
    return bytes(pdf.output())


def test_pdf_table_keeps_rows_columns_and_section(client):
    document_id = upload(client, "guide.pdf", pdf_with_table())
    service = client.app.state.service
    index = service.index_for("a" * 32, [document_id])
    context = service.context(index, service.find(index, "What are the possible causes?")[0])
    section = next(c for c in context if c["heading"] == "2. Possible causes")
    for area, meaning, wrong in AREAS[1:]:
        assert f"Area: {area}; Meaning: {meaning}; What can go wrong: {wrong}\n" in section["text"]
    assert "not confirmed" in section["text"]
    assert "support team" in section["text"] and section["place"] == "Page 1 to Page 2"  # goes on after the page break
    assert [c["heading"] for c in index.chunks if "Only a box" in c["text"]] == ["3. Next steps"]


def test_scanned_pdf_is_read_with_ocr(client):
    pdf = FPDF()
    pdf.add_page()
    pdf.image(text_picture("The gate code is 4821"), w=180)
    document_id = upload(client, "scan.pdf", bytes(pdf.output()))
    result = ask(client, "What is the gate code?", [document_id])
    assert "4821" in result["answer"] and result["sources"][0]["place"] == "Page 1"
    picture_id = result["sources"][0]["picture_id"]
    assert client.get(f"/api/pictures/{picture_id}", headers=ME).headers["content-type"] == "image/jpeg"
    assert client.get(f"/api/pictures/{picture_id}", headers=OTHER).status_code == 404


def test_word_with_table(client):
    doc = Document()
    doc.add_heading("Prices", 1)
    table = doc.add_table(2, 2)
    for cell, text in zip([c for r in table.rows for c in r.cells], ["Plan", "Price", "Gold", "Rs 499"]):
        cell.text = text
    result = ask(client, "What is the price of the Gold plan?", [upload(client, "prices.docx", saved(doc))])
    assert "Plan: Gold; Price: Rs 499" in result["answer"] and result["sources"][0]["heading"] == "Prices"


def test_powerpoint(client):
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[1])
    slide.shapes.title.text = "Roadmap"
    slide.placeholders[1].text = "The mobile app ships in June."
    result = ask(client, "When does the mobile app ship?", [upload(client, "deck.pptx", saved(deck))])
    assert "June" in result["answer"] and result["sources"][0]["place"] == "Slide 1"


def test_excel(client):
    book = Workbook()
    book.active.title = "Stock"
    for row in (["Product", "Units"], ["Speaker", 42], ["Cable", 7]):
        book.active.append(row)
    result = ask(client, "How many units of the speaker?", [upload(client, "stock.xlsx", saved(book))])
    assert "Product: Speaker; Units: 42" in result["answer"] and result["sources"][0]["place"] == "Sheet Stock"


@pytest.mark.parametrize("name,data", [
    ("a.csv", b"City,Days\nPune,3\nDelhi,2\n"),
    ("a.html", b"<nav>Pune menu</nav><h1>Delivery</h1><p>City Pune takes 3 days.</p><script>x()</script>"),
])
def test_csv_and_html(client, name, data):
    assert "3" in ask(client, "How many days for city Pune?", [upload(client, name, data)])["answer"]


def test_pictures_are_found_by_what_they_show(client):
    red = upload(client, "red.png", png(Image.new("RGB", (300, 300), "red")))
    blue = upload(client, "blue.png", png(Image.new("RGB", (300, 300), "blue")))
    result = ask(client, "show the red one", [red, blue])
    assert [p["document"] for p in result["pictures"]] == ["red.png"]


def test_audio_answer_has_a_time(client):
    result = ask(client, "What is the launch date?", [upload(client, "meeting.mp3", b"sound")])
    assert result["sources"][0]["place"] == "1:24"


@pytest.mark.parametrize("name,data", [("a.pdf", b"not a pdf"), ("a.txt", b"  "), ("a.png", b"x")])
def test_bad_files_get_a_clear_message(client, name, data):
    document = state(client, upload(client, name, data))
    assert document["status"] == "failed" and document["error"]


def test_unknown_file_type(client):
    assert client.post("/api/documents", files={"file": ("a.exe", b"x")}, headers=ME).status_code == 422


# Vector database ------------------------------------------------------------------
def test_vectors_are_kept_after_a_restart(tmp_path):
    settings = Settings(llm_api_key="", downloads="off", search_models="light", db_path=str(tmp_path / "a.db"),
                        qdrant_url="", qdrant_path=str(tmp_path / "qdrant"))
    with TestClient(create_app(settings, TestModels(settings))) as client:
        client.app.state.service.wait()
    app = create_app(settings, TestModels(settings))
    ids = [d["id"] for d in app.state.service.store.documents("a" * 32)]
    assert SENTENCES in app.state.service.index_for("a" * 32, ids).has  # before anything is embedded again
    app.state.service.stop()


def test_old_database_gets_its_vectors(tmp_path):
    path = str(tmp_path / "old.db")
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE documents (id TEXT PRIMARY KEY, workspace TEXT NOT NULL, name TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'processing', error TEXT NOT NULL DEFAULT '',
                embed_model TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE chunks (id INTEGER PRIMARY KEY, document_id TEXT NOT NULL, place TEXT NOT NULL, heading TEXT NOT NULL,
                text TEXT NOT NULL, vector BLOB, sentence_vectors BLOB, picture_id TEXT, picture_vector BLOB);
            INSERT INTO documents (id, workspace, name, status) VALUES ('old', 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', 'old.txt', 'ready');
            INSERT INTO chunks (document_id, place, heading, text) VALUES ('old', '', '', 'The gate code is 4821.');""")
    db.close()
    settings = Settings(llm_api_key="", downloads="off", search_models="light", db_path=path, qdrant_url="", qdrant_path=":memory:")
    with TestClient(create_app(settings, TestModels(settings))) as client:
        client.app.state.service.wait()
        assert SENTENCES in client.app.state.service.index_for("a" * 32, ["old"]).has
        assert "4821" in ask(client, "What is the gate code?", ["old"])["answer"]
        upload(client, "new.txt", b"The office opens at nine.")


def test_deleting_a_document_removes_its_vectors(client):
    document_id = upload(client, "secret.txt", b"The vault code word is pineapple.")
    vectors = client.app.state.service.vectors
    assert vectors.count(SENTENCES, [document_id]) == 1
    client.delete(f"/api/documents/{document_id}", headers=ME)
    assert vectors.count(SENTENCES, [document_id]) == 0


def test_keywords_still_work_when_qdrant_is_down(client, monkeypatch):
    def broken(*args, **kwargs):
        raise VectorsUnavailable("down")
    ask(client, CARD_QUESTION)
    monkeypatch.setattr(client.app.state.service.vectors, "search", broken)
    assert "5 to 7" in ask(client, CARD_QUESTION)["answer"]
    monkeypatch.setattr(client.app.state.service.vectors, "add", broken)
    assert "vector database" in state(client, upload(client, "a.txt", b"Some text."))["error"]


# Privacy ------------------------------------------------------------------------
def test_workspaces_are_private(client):
    document_id = upload(client, "secret.txt", b"The vault code word is pineapple.")
    assert document_id not in [d["id"] for d in documents(client, OTHER)]
    assert ask(client, "What is the vault code word?", [document_id], OTHER)["found"] is False
    assert client.delete(f"/api/documents/{document_id}", headers=OTHER).status_code == 404
    assert client.delete(f"/api/documents/{document_id}", headers=ME).status_code == 204
    assert ask(client, "What is the vault code word?", [document_id])["found"] is False


def test_samples_cannot_be_deleted(client):
    sample = documents(client)[0]
    assert client.delete(f"/api/documents/{sample['id']}", headers=ME).status_code == 404


# AI answers ---------------------------------------------------------------------
def test_ai_citations_are_checked_and_renumbered(make_client, monkeypatch):
    monkeypatch.setattr(ai, "chat", lambda *a, **k: "Refunds are sent [2]. Also this [99].")
    result = ask(make_client(**LLM), CARD_QUESTION)
    assert result["answer"] == "Refunds are sent [1]. Also this." and len(result["sources"]) == 1


def test_sources_written_together_are_split(make_client, monkeypatch):
    monkeypatch.setattr(ai, "chat", lambda *a, **k: "Refunds are sent [3, 1, 99].")
    result = ask(make_client(**LLM), CARD_QUESTION)
    assert result["answer"] == "Refunds are sent [1][2]." and len(result["sources"]) == 2


@pytest.mark.parametrize("reply", ["NOT_FOUND", "Trust me, it is fast."])
def test_ai_answer_without_evidence_is_rejected(make_client, monkeypatch, reply):
    monkeypatch.setattr(ai, "chat", lambda *a, **k: reply)
    assert ask(make_client(**LLM), CARD_QUESTION)["found"] is False


def test_invented_number_is_replaced_with_a_quote(make_client, monkeypatch):
    monkeypatch.setattr(ai, "chat", lambda *a, **k: "Refunds to cards take 90 working days [1].")
    result = ask(make_client(**LLM), CARD_QUESTION)
    assert result["mode"] == "quote" and "90" not in result["answer"]


def test_falls_back_to_quotes_when_ai_is_down(make_client, monkeypatch):
    def broken(*args, **kwargs):
        raise ai.AIError("the AI service is overloaded")
    monkeypatch.setattr(ai, "chat", broken)
    client = make_client(**LLM)
    result = ask(client, CARD_QUESTION)
    assert result["mode"] == "quote" and result["problem"] == "the AI service is overloaded"
    assert ask(client, "What is this document about?")["problem"] == "the AI service is overloaded"


def test_daily_ai_limit(make_client, monkeypatch):
    monkeypatch.setattr(ai, "chat", lambda *a, **k: "Yes [1].")
    client = make_client(**LLM, ai_answers_per_day=1)
    assert [ask(client, CARD_QUESTION)["mode"] for _ in range(2)] == ["ai", "quote"]


class FakeAI:
    """A small AI service on this computer, so the real network code is tested too."""

    def __init__(self):
        self.errors = []  # error codes to send before the next good replies
        self.calls, self.supported = [], '{"supported": true}'
        self.understood = '{"overview": false, "question": "How long do refunds to cards take?"}'
        self.searches = '{"searches": ["refund time for cards"]}'
        self.answer = "Refunds to cards take 5 to 7 working days [1]."
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                kind, text = fake.reply(body["messages"][0]["content"])
                fake.calls.append((kind, body["messages"][-1]["content"]))
                if fake.errors:
                    self.send_response(fake.errors.pop(0))
                    self.end_headers()
                    return
                self.send_response(200)
                self.end_headers()
                if body.get("stream"):
                    for piece in (text[i : i + 5] for i in range(0, len(text), 5)):
                        self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'content': piece}}]})}\n\n".encode())
                    self.wfile.write(b'data: {"choices": []}\n\ndata: [DONE]\n\n')
                else:
                    self.wfile.write(json.dumps({"choices": [{"message": {"content": text}}]}).encode())

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.options = {**LLM, "llm_base_url": f"http://127.0.0.1:{self.server.server_port}"}
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def reply(self, prompt):
        return {ai.UNDERSTAND_PROMPT: ("understand", self.understood), ai.CHECK_PROMPT: ("check", self.supported),
                ai.OTHER_WORDS_PROMPT: ("other words", self.searches),
                ai.NOTES_PROMPT: ("notes", "Notes."), ai.ANSWER_PROMPT: ("answer", self.answer),
                ai.SUMMARY_PROMPT: ("summary", "A shop policy. It was written by 987654 people.")}[prompt]

    def kinds(self):
        return [kind for kind, _ in self.calls]


@pytest.fixture
def fake_ai():
    fake = FakeAI()
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


def stream(client, question, history=()):
    body = {"question": question, "document_ids": [d["id"] for d in documents(client)], "history": list(history)}
    response = client.post("/api/ask/stream", json=body, headers=ME)
    assert response.status_code == 200
    return [json.loads(line) for line in response.text.splitlines()]


def test_stream_sends_the_text_and_then_the_checked_answer(make_client, fake_ai):
    events = stream(make_client(**fake_ai.options), CARD_QUESTION)
    assert "".join(e["text"] for e in events if e["type"] == "text") == fake_ai.answer
    result = events[-1]["result"]
    assert result["mode"] == "ai" and result["checked"] is True and result["answer"] == fake_ai.answer
    assert "5 to 7" in result["sources"][0]["highlight"]


def test_stream_never_shows_the_not_found_code(make_client, fake_ai):
    fake_ai.answer = "NOT_FOUND"
    events = stream(make_client(**fake_ai.options), CARD_QUESTION)
    assert not [e for e in events if e["type"] == "text"] and events[-1]["result"]["found"] is False


def test_unsupported_answer_is_replaced_with_a_quote(make_client, fake_ai):
    fake_ai.supported, fake_ai.answer = '{"supported": false}', "Refunds to cards are instant [1]."
    result = ask(make_client(**fake_ai.options), CARD_QUESTION)
    assert result["mode"] == "quote" and "instant" not in result["answer"]


def test_short_documents_are_read_completely(make_client, fake_ai):
    client = make_client(**fake_ai.options)
    ask(client, "Is there something about broken headphones?")
    sent = dict(fake_ai.calls)["answer"]
    assert "hygiene seal" in sent and "tries to deliver 3 times" in sent and "dead drivers" in sent
    fake_ai.answer = "NOT_FOUND"
    fake_ai.calls.clear()
    assert ask(client, CARD_QUESTION)["found"] is False and "other words" not in fake_ai.kinds()


def test_second_search_with_other_words(make_client, fake_ai):
    client = make_client(**fake_ai.options, whole_chars=0, top_k=1, neighbours=0)
    fake_ai.answer = "NOT_FOUND"
    fake_ai.calls.clear()  # the summaries of the samples
    result = ask(client, "Can I change where the parcel goes?")
    assert result["found"] is False and fake_ai.kinds() == ["answer", "other words", "answer"]
    first, second = [text for kind, text in fake_ai.calls if kind == "answer"]
    assert "5 to 7 working days" not in first and "5 to 7 working days" in second


def test_busy_ai_is_asked_again(make_client, fake_ai, monkeypatch):
    monkeypatch.setattr(ai.time, "sleep", lambda seconds: None)
    client = make_client(**fake_ai.options)
    fake_ai.errors = [503]
    assert stream(client, CARD_QUESTION)[-1]["result"]["mode"] == "ai"


def test_backup_ai_answers_when_the_first_one_fails(make_client, fake_ai):
    backup = dict(backup_base_url=fake_ai.options["llm_base_url"], backup_api_key="k", backup_model="m")
    client = make_client(**{**LLM, "llm_base_url": "http://127.0.0.1:9"}, **backup)
    result = stream(client, CARD_QUESTION)[-1]["result"]
    assert result["mode"] == "ai" and result["problem"] == ""


@pytest.mark.parametrize("code,words", [(429, "limit"), (401, "key"), (404, "model"), (400, "did not accept")])
def test_ai_errors_are_explained(make_client, fake_ai, monkeypatch, code, words):
    monkeypatch.setattr(ai.time, "sleep", lambda seconds: None)
    client = make_client(**fake_ai.options)
    fake_ai.errors = [code] * 9
    result = ask(client, CARD_QUESTION)
    assert result["mode"] == "quote" and words in result["problem"] and str(code) in result["problem"]


def test_calculated_number_is_shown_only_after_the_check(make_client, fake_ai):
    fake_ai.answer = "1. Refunds to cards take up to 7 days, so about 168 hours [1]."
    client = make_client(**fake_ai.options)
    assert ask(client, CARD_QUESTION)["mode"] == "ai"
    fake_ai.supported = '{"supported": false}'
    result = ask(client, CARD_QUESTION)
    assert result["mode"] == "quote" and result["problem"]


def test_failed_check_is_reported(make_client, fake_ai):
    fake_ai.supported = "I am not sure"
    result = ask(make_client(**fake_ai.options), CARD_QUESTION)
    assert result["mode"] == "ai" and result["checked"] is False


def test_check_can_be_turned_off(make_client, fake_ai):
    result = ask(make_client(**fake_ai.options, check_answers="off"), CARD_QUESTION)
    assert result["mode"] == "ai" and result["checked"] is None and "check" not in fake_ai.kinds()


def test_follow_up_question_is_rewritten(make_client, fake_ai):
    client = make_client(**fake_ai.options)
    history = [{"question": "Do you refund to cards?", "answer": "Yes."}]
    result = stream(client, "How long does it take?", history)[-1]["result"]
    assert result["searched"] == CARD_QUESTION and result["sources"][0]["heading"] == "Refund timing"
    assert "Do you refund to cards?" in dict(fake_ai.calls)["understand"]
    fake_ai.understood = '{"overview": false, "question": "Is it 5000 days?"}'  # nobody mentioned 5000
    assert stream(client, "How long does it take?", history)[-1]["result"]["searched"] == ""


def test_clear_first_question_needs_no_extra_call(make_client, fake_ai):
    ask(make_client(**fake_ai.options), CARD_QUESTION)
    assert "understand" not in fake_ai.kinds()


def test_overview_uses_the_saved_summary(make_client, fake_ai):
    client = make_client(**fake_ai.options)
    document_id = upload(client, "policy.txt", b"Items can be sent back within 30 days.")
    before = len(fake_ai.calls)
    result = ask(client, "What is this document about?", [document_id])
    assert result["mode"] == "summary" and len(fake_ai.calls) == before
    assert result["answer"] == "A shop policy."  # the sentence with an invented number is gone


def test_ai_can_recognise_an_overview_question(make_client, fake_ai):
    fake_ai.understood = '{"overview": true, "question": "What is the warranty document about?"}'
    result = ask(make_client(**fake_ai.options), "so whats the warranty document about then")
    assert result["mode"] == "summary" and "returns-and-refunds.md" not in result["answer"]


def test_document_from_before_ai_gets_its_summary_when_asked(make_client, fake_ai):
    make_client()
    client = make_client(**fake_ai.options)
    assert "summary" not in fake_ai.kinds()
    result = ask(client, "Summarize these documents")
    assert result["mode"] == "summary" and fake_ai.kinds().count("summary") == 3


def test_overview_without_ai_shows_the_headings(client):
    result = ask(client, "What is this document about?")
    assert result["found"] and result["mode"] == "outline" and "Refund timing" in result["answer"]


def test_overview_stays_private(client):
    document_id = upload(client, "secret.txt", b"The vault code word is pineapple.")
    result = ask(client, "What is this document about?", [document_id], OTHER)
    assert result["found"] is False and "pineapple" not in json.dumps(result)


@pytest.mark.parametrize("question", [
    "What is this document about?", "what's this about", "Can you summarize this PDF please?", "Summarise",
    "Give me a short summary of the document", "What are the main points?", "What are these documents about?"])
def test_clear_overview_questions(question):
    assert is_overview(question)


@pytest.mark.parametrize("question", [
    CARD_QUESTION, "What is the document retention policy?", "What does this document say about refunds?",
    "What are the main points of the refund rules?", "What is the warranty about?"])
def test_other_questions_are_not_taken_for_overviews(question):
    assert not is_overview(question)
    assert may_be_overview("so whats the pdf about then") and not may_be_overview(CARD_QUESTION)


def test_long_documents_are_sampled_from_start_to_end():
    chunks = [{"heading": "", "text": f"{i} " + "x" * 10_000} for i in range(100)]  # 1 million letters
    parts, sampled = sections(chunks)
    assert sampled and len(parts) == MAX_SECTIONS and parts[0].startswith("0 ") and "99 x" in parts[-1]


def test_neighbours_are_joined_without_repeating_text():
    text = " ".join(f"Sentence number {n} says something about the rules." for n in range(60))
    chunks = [{"id": i, "document_id": "d", "place": f"Page {i}", "heading": h, "text": t, "picture_id": None}
              for i, (h, t) in enumerate(chunk_text(f"# Rules\n{text}\n# Other\nSomething else."))]
    index = SearchIndex(chunks)
    middle = index.with_neighbours([chunks[1]], 1)[0]
    assert middle["text"] in text and middle["place"] == "Page 0 to Page 2"
    assert len(middle["text"]) > len(chunks[1]["text"]) * 2
    assert index.with_neighbours([chunks[-1]], 1) == [chunks[-1]]  # never crosses a heading
    assert index.with_neighbours([chunks[1]], 0) == [chunks[1]]
    both = index.with_neighbours([chunks[1], chunks[2]], 1)
    assert chunks[2]["text"] not in both[0]["text"]  # passages that were both found stay separate


# Small parts --------------------------------------------------------------------
def test_cleaning():
    assert clean_text("The transpor-\ntation  of\u00a0ﬁles\u200b") == "The transportation of files"
    facts = ["Rule 1 is about safety.", "Rule 2 is about leave.", "Rule 3 is about travel."]
    pages = clean_pdf_pages([
        f"ACME Handbook | {n}\n{fact}\nThis long line was cut by the edge\nof the paper on sheet {n}.\nPage {n} of 3"
        for n, fact in enumerate(facts, 1)])
    # Headers and page numbers go, facts with numbers stay, and cut lines are joined.
    assert pages[1] == "Rule 2 is about leave.\nThis long line was cut by the edge of the paper on sheet 2."


def test_sentence_across_two_pages_is_kept_whole():
    pages = clean_pdf_pages(["The contract can be ended by either side with a notice", "of 60 days. Fees are not refunded."])
    assert pages == ["The contract can be ended by either side with a notice of 60 days.", "Fees are not refunded."]


def test_abbreviations_do_not_split_sentences():
    assert split_sentences("Pay Rs. 499 to Dr. A. Rao. Then wait.") == ["Pay Rs. 499 to Dr. A. Rao.", "Then wait."]


def test_chunks_stay_small_and_keep_headings():
    chunks = chunk_text("# Rules\n" + "This is a sentence about rules. " * 80 + "x" * 2000)
    assert len(chunks) > 3 and all(len(text) <= 700 and heading == "Rules" for heading, text in chunks)


def test_interrupted_upload_is_marked(tmp_path):
    path = str(tmp_path / "a.db")
    Store(path).create("w", "big.pdf")
    assert Store(path).documents("w")[0]["status"] == "failed"
