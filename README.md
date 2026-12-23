# Answer Desk

A RAG chatbot that answers questions from your files and highlights the sentence behind each answer. If the files don't cover a question, it says so instead of guessing.

![Answer Desk answering from the sample documents, and refusing a question they do not cover](docs/screenshot.png)

## Features

- **Files:** PDF (also scanned), Word, PowerPoint, Excel, CSV, HTML, text, Markdown, pictures, audio and video
- **Sources:** every answer links to its page, slide, sheet or time in the recording
- **Search:** keywords (BM25) and embeddings together, then a reranker, in about 60 ms for 1,000 passages
- **Small:** the default models are 16 MB and install with the app
- **Pictures:** text is read with OCR, and pictures can be found by what they show (CLIP)
- **Short documents:** up to about 15 pages are read by the AI from start to end, so nothing can be missed
- **Second search:** if the AI does not find the answer in a longer document, the app searches again with other words
- **Tables and headings in PDFs:** each table row keeps its column names, and every passage knows its section
- **Whole documents:** "What is this document about?" is answered from a summary made when the file is added
- **Follow-up questions:** "What about its price?" is rewritten into a full question before searching (needs AI)
- **Live answers:** the answer appears while it is being written, marked as a draft until it is checked
- **Safety checks:** a draft without a valid source, or that a second AI call finds unsupported, is replaced with a quote or "no clear answer"
- **Fixed reply format:** every reply is checked against a schema before it reaches the frontend
- **Clear AI errors:** if the AI fails, the app says why. A second AI service can take over (`BACKUP_LLM_...` in `.env`)
- **Fallback:** without an AI key, it answers with exact quotes

**Built with:** Vue 3, Vuetify, Pinia, Python, FastAPI, Qdrant, SQLite, ONNX models

## Run it on your computer

You need Python 3.11 to 3.13 and Node.js 22+. The commands below are for Windows.

**Terminal 1: backend**

```
cd backend
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m uvicorn app.main:create_app --factory
```

**Terminal 2: frontend**

```
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. On Mac or Linux, use `.venv/bin/python` instead of `.venv\Scripts\python`.

## Models

| Model | Used for | Download |
|---|---|---|
| WordLlama and a small trained reranker | Search (default, "light") | None, installs with the app |
| RapidOCR | Text in pictures and scans | None, installs with the app |
| bge-small-en-v1.5 and ms-marco-MiniLM-L-6-v2 | Search ("full", optional) | about 150 MB |
| CLIP ViT-B/32 | Finding pictures by what they show | about 600 MB, with the first picture |
| Whisper base | Audio and video | about 150 MB, with the first recording |

To try the full search models, set `SEARCH_MODELS=full` in `backend/.env`. They understand wording better but are slower. To avoid all downloads, set `MODEL_DOWNLOADS=off`; audio, video and finding pictures by what they show then stop working.

WordLlama is published under the MIT license and was made from the word vectors of larger models such as LLaMA 2.

## Turn on AI answers

Copy `backend/.env.example` to `backend/.env`, fill in `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL`, then restart the backend. The file has an example for Google Gemini, which has a free plan. Never upload `.env`; Git already ignores it.

With AI on, the text of every file you upload is sent to that service to write its summary (long files in part). Your questions, recent answers and the best passages are sent too. With `VISION_MODEL` set, uploaded pictures are sent too. Everything else stays on your computer.

One question uses 2 AI calls, or 3 when it is a follow-up or may be about a whole document. A second search adds up to 3 more. Each upload uses 1 call for its summary, or up to 5 for a very long document. Set `CHECK_ANSWERS=off` to save one call per question; answers are then faster but less safe.

## Vector database

Embeddings are stored in [Qdrant](https://qdrant.tech); text and pictures stay in SQLite. By default Qdrant runs inside the app and saves to `backend/data/qdrant`, so there is nothing to start. This suits up to about 20,000 passages, and only one backend can use the folder at a time.

For more, run a Qdrant server and set `QDRANT_URL=http://localhost:6333` in `backend/.env`:

```
docker run -p 6333:6333 -v qdrant_data:/qdrant/storage qdrant/qdrant
```

Qdrant Cloud works too: set `QDRANT_URL` and `QDRANT_API_KEY`. Your embeddings are then stored there. Missing embeddings are made again when the backend starts, so you can switch without uploading files again.

## How it works

| Step | File | What happens |
|---|---|---|
| 1. Read | `parsing.py`, `pdf_layout.py` | Takes text, tables, headings and pictures out of the file |
| 2. Clean | `cleaning.py` | Removes repeated headers, footers and page numbers, and joins cut words and lines |
| 3. Cut | `chunking.py` | Makes passages of up to 700 characters that never cross a heading |
| 4. Embed | `models.py` | Turns every sentence into a vector, in one batch |
| 5. Understand | `overview.py`, `ai.py` | Sends questions about a whole document to its summary, and rewrites follow-up questions |
| 6. Search | `retrieval.py`, `vectors.py` | Merges the keyword and embedding rankings |
| 7. Rerank | `light.py` | Scores the best 20 passages with seven signals and keeps 4 |
| 8. Answer | `ai.py` | Takes the whole section of each passage, then asks the AI to answer from it, or to say they hold no answer |
| 9. Check | `service.py`, `ai.py` | Checks citations and numbers, then asks the AI if the sources support the answer |

The time of each step is shown under every answer.

## Measure it

```
cd backend
.venv\Scripts\python -m pytest
.venv\Scripts\python -m evaluation.retrieval
.venv\Scripts\python -m evaluation.answers
```

- `evaluation.retrieval` measures search quality and speed. Add `--full` to compare the larger models. No AI key needed.
- `evaluation.answers` measures faithfulness, answer relevance, context precision, context recall, correctness, and how often trick questions get an answer. It needs an AI key and makes about 120 calls.
- `evaluation.train` learns the reranker weights again.

All use [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) (CC BY-SA 4.0), which downloads on the first run. The reranker is tuned on 20 articles and scored on 15 others.

**Results on the 15 scoring articles** (one document of 74,848 words, 600 questions of each kind):

| | Keywords only | Light models |
|---|---|---|
| Right passage is among the 4 sent to the AI | 93.0% | 95.2% |
| Right passage is first (quote mode) | 75.2% | 80.2% |
| Quoted sentence holds the answer (quote mode) | 68.3% | 72.8% |
| Unrelated questions refused (quote mode) | 83.8% | 93.3% |
| Trick questions refused (quote mode) | 11.2% | 16.0% |
| Median search time | 0.2 ms | 60 ms (built-in Qdrant) |

With the full models, and with the passages around each result (`NEIGHBOURS=1`), on 300 of the questions:

| | Light models | Full models |
|---|---|---|
| Answer is in the 4 passages found | 95.0% | 98.0% |
| Answer is in the text sent to the AI, with neighbours | 96.3% | 98.7% |
| Median search time | 51 ms | 479 ms |

Neighbours double the text the AI reads. The answers written by an AI have not been measured yet.

## Limits

- Without an AI key, everyday wording is a weak spot: "How many holidays do I get?" may not match "18 days of paid leave". The app then shows the closest passage and says that it is not sure.
- PDF tables are only recognised when they have drawn lines. Tables without lines, and those with merged column names, are read as plain text.
- PDF headings are found by their letter size, so headings that look like normal text are missed.
- The reading order of multi-column pages can be wrong.
- For video, only the speech is searched, not the images.
- OCR reads printed English best. Handwriting is unreliable.
- An AI answer can still misread a correct source, and the second check can miss it.
- A summary of a long document (more than about 600,000 characters) is based on parts of it. Summaries have no source links.
- Without an AI key, "What is this document about?" shows the headings, and follow-up questions are not understood.
- There are no user accounts. Add login before using it with confidential documents.
- The sample shop policies are fictional.
