# Company Policy Chatbot (RAG)

![Tests](https://github.com/Fahmiridhwan26/AiChatbot/actions/workflows/tests.yml/badge.svg)

A question-answering chatbot that answers employee questions **only from a company policy PDF**, and shows the exact policy sections it used. It refuses questions the policy does not cover instead of making up an answer.

It is a small but complete service: a **FastAPI backend** (API-key authentication, rate limiting, structured logging, SQLite storage, user feedback) with a **Streamlit frontend**, **Pinecone** for vector search and **OpenAI** for answer generation. Quality is measured with an LLM judge on **26 tuning questions** and **15 unseen questions** (13 of the 15 passed), and **117 automated tests** run on every push. Both parts run in **Docker** and start together with one command.

<p align="center">
  <img src="assets/chat-screenshot.png" alt="The chat page answering a question about medical leave days, with the policy section it used shown under Sources" width="700">
</p>

> **About the data:** the policy document is a synthetic HR manual for a made-up company ("ABC Technologies Sdn. Bhd."), written to resemble a real policy handbook. No real company data is used.

---

## What it does

- Reads a policy PDF, splits it by section, and stores each section as a searchable vector.
- Finds the most relevant sections for a question and passes only those to the LLM.
- Answers from those sections and shows which sections (with page and similarity score) were used.
- Says "I don't know." when nothing in the policy matches, without calling the LLM at all.
- For questions where the answer depends on a missing detail (for example "How many days of annual leave do I get?", which depends on years of service), lists every possible answer and says which detail decides it.
- Lets users rate each answer with a thumbs up or down, and stores every question, answer and rating so weak answers can be found and fixed.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["Ingest (run once, or when the PDF changes)"]
        A[Policy PDF] --> B[loader.py<br/>PyMuPDF: sections by heading]
        B --> C[chunker.py<br/>split + stable ids]
        C --> D[embedder.py<br/>MiniLM, 384 dims]
        D --> E[(Pinecone<br/>cosine index)]
    end

    subgraph Serve["Serve (every question)"]
        U[Streamlit UI<br/>app.py] -->|"POST /ask<br/>X-API-Key"| F[FastAPI api.py<br/>request id + logging]
        F --> G[auth.py<br/>API key, role, rate limit]
        G --> H[llm.py]
        H --> I[retriever.py<br/>embed question, top 2]
        I --> E
        H -->|score >= 0.2| J[OpenAI<br/>gpt-4o-mini]
        H -.->|score < 0.2| K["I don't know.<br/>no LLM call"]
        F --> L[(SQLite<br/>questions, sources, feedback)]
        F --> M[/logs: JSON lines/]
    end
```

**Request flow for one question**

1. Streamlit sends `POST /ask` with the question and its API key.
2. The API gives the request an id, checks the key (401 if invalid), and checks the rate limit (429 if exceeded). Only then does it touch Pinecone or OpenAI.
3. The input is validated (3–500 characters).
4. The question is embedded and the 2 closest policy sections are fetched from Pinecone.
5. Sections scoring below the cutoff (`min_score = 0.2`) are dropped. If none remain, the answer is "I don't know." and the LLM is never called.
6. Otherwise the remaining sections and the question go to `gpt-4o-mini`, with instructions to answer only from the excerpts.
7. The question, answer, sources and latency are saved to SQLite. If that save fails, the user still gets the answer and the failure is logged.
8. The API returns the answer, the sources, the time taken and the `request_id`. Streamlit uses that id to send the thumbs up or down.

## Project structure

```
.
├── api.py               FastAPI app: endpoints, request-id middleware, error mapping
├── auth.py              API-key authentication, roles, rate limiter
├── db.py                SQLite storage, migrations, feedback, retention
├── app.py               Streamlit chat UI (a client of the API)
├── llm.py               Relevance cutoff, prompt, OpenAI call, ChatbotError
├── retriever.py         Retrieval pipeline: dense search by default, optional hybrid + re-rank
├── hybrid.py            BM25, Reciprocal Rank Fusion, de-duplication, cross-encoder re-ranking
├── embedder.py          sentence-transformers wrapper (all-MiniLM-L6-v2)
├── store.py             Pinecone client, index name, namespace
├── ingest.py            Load → chunk → embed → upsert (safe to re-run)
├── loader.py            PDF (PyMuPDF) and .txt (LangChain TextLoader) readers
├── chunker.py           Section-aware chunking, overlap, stable chunk ids
├── logging_setup.py     JSON logging with a per-request id
├── log_summary.py       Turns the log file into latency and token numbers
├── evaluate.py          Retrieval evaluation against the live index
├── judge_eval.py        End-to-end answer evaluation with an LLM judge
├── benchmark_retrieval.py  Compares dense, BM25, hybrid and hybrid + re-rank
├── debug.py             Step-by-step diagnostic for one question
├── eval_set.json        26 evaluation questions (used to tune the cutoff)
├── eval_set_unseen.json  15 harder questions, not used for tuning
├── docs/                Source documents
├── assets/              Screenshot used in this README
├── Dockerfile           API image
├── Dockerfile.ui        Streamlit image
├── docker-compose.yml   Starts both containers and keeps the database in a volume
├── healthcheck.py       Asks the API "are you alive?" (used by Docker)
├── requirements-api.txt, requirements-ui.txt   Packages for each image
├── .env.example         Template for your .env (no real keys)
├── DEPLOYMENT.md        Docker commands, design choices and host notes
├── tests/               117 pytest tests
└── .github/workflows/   CI: runs the tests, then builds and checks both containers
```

## Tech stack

| Part | Choice |
|---|---|
| Backend | FastAPI, Pydantic |
| Frontend | Streamlit |
| Embeddings | `all-MiniLM-L6-v2` (sentence-transformers, 384 dimensions) |
| Vector database | Pinecone (serverless, cosine similarity) |
| Application database | SQLite (WAL mode, versioned migrations) |
| LLM | OpenAI `gpt-4o-mini` |
| PDF parsing | PyMuPDF |
| Containers | Docker, Docker Compose |
| Testing | pytest, GitHub Actions |
| Environment | uv |

## Setup

**Requirements:** [uv](https://docs.astral.sh/uv/), an OpenAI API key and a Pinecone API key. The project uses Python 3.14 (see `.python-version`), which uv can download for you. The Docker images and CI use Python 3.12.

```bash
git clone https://github.com/Fahmiridhwan26/AiChatbot.git
cd AiChatbot
uv sync
```

Create a `.env` file in the project folder (it is git-ignored). You can copy `.env.example` to start. Make each API key with
`uv run python -c "import secrets; print(secrets.token_urlsafe(32))"`.

```
OPENAI_API_KEY=your-openai-key
PINECONE_API_KEY=your-pinecone-key

# Who may call the API, as name:role:key (roles: user, admin)
API_KEYS=streamlit:user:KEY_ONE,admin:admin:KEY_TWO

# The key the Streamlit app sends (same as the streamlit key above)
API_KEY=KEY_ONE

# Optional
RATE_LIMIT_PER_MINUTE=20

# Optional retrieval settings (these defaults are the plain dense-vector pipeline)
# dense or hybrid (bm25 exists for benchmarking only)
RETRIEVAL_MODE=dense
# true = cross-encoder re-ranking
RERANK=false
# Reciprocal Rank Fusion constant
RRF_K=60
# Chunks fetched when fusing or re-ranking
DENSE_CANDIDATES=10
BM25_CANDIDATES=10
RERANK_CANDIDATES=8
# Empty = off
RERANK_MIN_SCORE=
```

Put your PDF (or `.txt` files) in `docs/`, then build the index:

```bash
uv run python ingest.py
```

Then run the app, either directly (below) or [with Docker](#run-with-docker). To run it directly, start the backend and the frontend in two terminals:

```bash
uv run uvicorn api:app --reload
uv run streamlit run app.py
```

Interactive API docs are at http://localhost:8000/docs. Click **Authorize** and paste a key to try the protected endpoints.

## Run with Docker

You need Docker Desktop running, a filled-in `.env`, and the Pinecone index already built with `ingest.py` (see [Setup](#setup)). Ingestion is not part of the images.

```bash
docker compose up --build
```

Open http://localhost:8501 when both containers are healthy. The first build is slow because it downloads PyTorch and the embedding model.

```mermaid
flowchart LR
    B[Browser] -->|8501| UI["ui container<br/>Streamlit"]
    UI -->|"http://api:8000"| API["api container<br/>FastAPI + MiniLM"]
    API --> V[("chatbot-data volume<br/>SQLite")]
    API --> P[(Pinecone)]
    API --> O[OpenAI]
```

- **Two images.** The chat page does not need PyTorch, so it has its own small set of packages.
- **The UI waits for the API.** Compose starts `ui` only after the API's health check passes, because the API needs time to load the embedding model.
- **No keys in the images.** `.dockerignore` keeps `.env` out, and Compose passes the keys in at start. The UI container gets only its own API key, not the OpenAI or Pinecone keys.
- **Data survives a rebuild.** The database is in a Docker volume. `docker compose down` keeps it, and `docker compose down -v` deletes it.
- **Not run as root.** Both containers use a normal user.
- **Code is copied in at build time**, so run `docker compose up --build` again after changing it.
- **Re-ranking is off in the image.** The API container cannot download models at run time, so `RERANK=true` first needs a build with `PRELOAD_RERANKER=1` (see the `Dockerfile`).

Useful commands:

```bash
docker compose ps             # are both containers healthy?
docker compose logs -f api    # live API logs
docker compose down           # stop (keeps the database)
```

**Memory use** on my Windows PC, from one `docker stats` reading (not a load test):

| Container | Memory |
|---|---|
| `api` (FastAPI + embedding model) | 388.5 MiB |
| `ui` (Streamlit) | 70.3 MiB |

**Status:** both containers run and answer policy questions on my PC. This is a portfolio project, so I run it locally and chose not to host it online. Notes on what hosting would need are in [DEPLOYMENT.md](DEPLOYMENT.md).

## API

All endpoints except `/health` need an `X-API-Key` header.

| Endpoint | Role | Purpose |
|---|---|---|
| `POST /ask` | user, admin | Answer a question from the policy |
| `POST /feedback` | user, admin | Rate an answer you asked for (thumbs up or down) |
| `GET /admin/stats` | admin | Totals: questions, refusals, average latency, ratings (no question text) |
| `GET /admin/downvotes` | admin | Recent answers rated down, with the question text |
| `GET /health` | public | Is the process alive? |

### `POST /ask`

Request:

```json
{ "question": "What is the annual dental coverage limit?" }
```

Response (example):

```json
{
  "request_id": "a469659c6c4c",
  "answer": "Dental treatment is limited to RM300 per year (Employee Medical Insurance Policy).",
  "sources": [
    {
      "source": "ABC-Tech.Policy.pdf",
      "heading": "Employee Medical Insurance Policy",
      "page": 3,
      "score": 0.61,
      "text": "..."
    }
  ],
  "latency_ms": 1450
}
```

### `POST /feedback`

```json
{ "request_id": "a469659c6c4c", "rating": "down", "comment": "too vague" }
```

`rating` is `"up"` or `"down"`, and `comment` is optional (up to 500 characters). Only the client that asked a question can rate its answer.

### Status codes

| Status | Meaning |
|---|---|
| 200 | Success. This includes a refusal ("I don't know." with an empty `sources` list). |
| 401 | Missing or invalid API key. |
| 403 | Valid key, but the role is not allowed (for example a user calling an admin endpoint). |
| 404 | Unknown `request_id`, or an answer that belongs to a different client. |
| 422 | Invalid request: missing field, wrong type, question shorter than 3 or longer than 500 characters. |
| 429 | Rate limit exceeded. The `Retry-After` header says how many seconds to wait. |
| 503 | Pinecone, OpenAI or the database is unavailable. The response is generic; details go to the server log only. |

## Data model

```mermaid
erDiagram
    queries ||--o{ query_sources : "uses"
    queries ||--o| feedback : "may have"
    queries {
        int id PK
        text request_id UK
        text created_at
        text question
        text answer
        int refused
        int latency_ms
        text client
    }
    query_sources {
        int id PK
        int query_id FK
        text source
        text heading
        int page
        real score
    }
    feedback {
        int id PK
        int query_id FK
        int rating
        text comment
        text created_at
    }
```

The database enforces its own rules: `UNIQUE` request ids, one rating per question, a `CHECK` that a rating is only +1 or -1, and `ON DELETE CASCADE` so deleting a question removes its sources and rating. All queries use parameter placeholders, so user text is never run as SQL. Schema changes are versioned migrations (`PRAGMA user_version`); an older database upgrades itself on startup without losing rows.

`uv run python db.py` prints totals and the latest thumbs-down answers, which is the list of things to fix next.

## Design decisions

**PDF parsing with font sizes.** The first PDF library produced one word per line for this document, which destroyed sentences. PyMuPDF rebuilds lines by position and exposes font sizes. A line is treated as a heading if it is at least 1.2× the most common body font size. If no headings are found, the loader falls back to one section per page.

**Chunking by policy section.** Each section is split to at most 1,400 characters with 150 characters of overlap, and the section heading is added to the start of every chunk so a chunk always states what it is about. The current policy produces 15 chunks.

**Idempotent ingestion.** Chunk ids are built from the file name, heading and chunk number. Re-running `ingest.py` replaces records instead of duplicating them, and the namespace is cleared first so deleted text cannot linger.

**A relevance cutoff before the LLM.** Results with a cosine score below `0.2` are discarded. Off-topic questions are refused without an LLM call, which also saves cost. The value was chosen from the data: the highest off-topic score was 0.12 and the lowest correct match was 0.26.

**Prompt design for conditional questions.** A strict "answer only from the context, otherwise say I don't know" prompt made the model refuse the annual-leave question, because the policy gives 12, 16 or 20 days depending on years of service. The prompt now tells the model to list every possibility and state which detail decides it, and to refuse only when the topic is not covered at all.

**Errors as exceptions, not strings.** Failures in Pinecone, OpenAI or configuration raise `ChatbotError`. The API turns that into a 503 with a generic message and logs the real cause, so internal details and keys never reach the client.

**Recording must never break answering.** If the database write fails, the user still gets their answer and the failure is logged as `db_write_failed`.

**Authentication and authorization.** Callers send an API key. Only a SHA-256 hash of each key is held in memory, keys are compared in constant time, and a missing or malformed configuration refuses everyone (fail closed). Two roles exist: `user` for asking and rating, `admin` for the statistics endpoints. The Streamlit app holds its key on the server side, so it is never sent to a visitor's browser. Authentication runs before any Pinecone or OpenAI call, so an anonymous request costs nothing.

**Rate limiting.** A sliding window per client (20 requests a minute by default) returns 429 with `Retry-After`. It is thread-safe and takes an injectable clock, so the tests run instantly.

**Ownership of feedback.** The database records which client asked each question, and only that client can rate the answer. A different client gets the same 404 as for an unknown id, so ids are not revealed.

## Observability

Every request gets a 12-character id, returned in the `X-Request-ID` header and stamped on every log line from that request. Logs are one JSON object per line, written to the terminal and to a rotating file (`logs/app.log`). In Docker they go to the terminal only.

```json
{"event": "retrieval", "request_id": "caa0fa747511", "retrieval_ms": 118, "top_score": 0.61, "results": 2, "above_cutoff": 1, "question_chars": 25}
{"event": "llm_call", "request_id": "caa0fa747511", "model": "gpt-4o-mini", "llm_ms": 840, "prompt_tokens": 410, "completion_tokens": 18}
{"event": "request_finished", "request_id": "caa0fa747511", "method": "POST", "path": "/ask", "status": 200, "duration_ms": 972}
```

(Illustrative values.) Logs record timings, status codes, scores and token counts, and the question's **length only, never its text**, because HR questions can be sensitive. The question text is kept in the database, which is one controlled place that supports deletion (`delete_older_than(days)`).

```bash
uv run python log_summary.py     # request count, p50 / p95 latency, refusals, token totals
```

## Evaluation

Quality is measured, not assumed. There are two question sets: the original 26 questions, which I also used to tune the cutoff, and 15 [unseen questions](#unseen-questions-a-fairer-check) for a fairer check.

`eval_set.json` has 26 questions:

| Type | Count | What it tests |
|---|---|---|
| direct | 11 | Questions worded like the policy |
| paraphrase | 6 | Same meaning, different words ("suspicious email" vs "phishing") |
| conditional | 3 | Answers that depend on a detail the user may not give |
| off_topic | 3 | Nothing in the policy should match |
| near_topic | 3 | HR-sounding but not in the policy (salary, paternity leave, stock options) |

**1. Retrieval evaluation (`evaluate.py`)** checks whether the chunk containing the correct answer is retrieved and scores above the cutoff. It first validates the evaluation set itself: every expected phrase must appear in exactly one chunk, so a typo in the test cannot look like a bot failure.

**2. Answer evaluation (`judge_eval.py`)** sends the chatbot's real answers to a second LLM acting as a judge, which scores each answer for *faithfulness* (only claims supported by the retrieved sources) and *correctness* (matches the policy). Near-topic questions pass only if the bot refuses. The judge runs at temperature 0 and returns JSON.

### Results on the original 26 questions

Latest run: `min_score = 0.2`, `top_k = 2`.

| Question type | Retrieval check (`evaluate.py`) | Answer check (`judge_eval.py`) |
|---|---|---|
| Direct (11) | 11/11 | 11/11 |
| Paraphrase (6) | 6/6 | 6/6 |
| Conditional (3) | 3/3 | 3/3 |
| Off-topic (3) | 3/3 refused by the cutoff | 3/3 refused |
| Near-topic (3) | not scored (2 of 3 passed the cutoff, so the LLM had to refuse) | 3/3 refused |

| Overall metric | Result |
|---|---|
| Correct chunk retrieved (answerable questions) | 20/20 |
| Correct chunk ranked first | 20/20 |
| Faithful answers (answerable questions) | 20/20 |
| Correct answers (answerable questions) | 20/20 |

How the cutoff change affected retrieval:

| Run | `min_score` | Answerable found | Off-topic refused |
|---|---|---|---|
| First run | 0.3 | 19/20 | 3/3 |
| After tuning | 0.2 | 20/20 | 3/3 |

The one early miss ("What should I do if I receive a suspicious email?", score 0.26) was a vocabulary gap: the policy says "phishing". Lowering the cutoff from 0.3 to 0.2 fixed it while keeping every off-topic question refused.

```bash
uv run python evaluate.py      # retrieval
uv run python judge_eval.py    # end-to-end answers (uses the OpenAI API)
```

### Unseen questions: a fairer check

The 20/20 above comes from the same questions the cutoff was tuned on, so it can look better than it really is. `eval_set_unseen.json` has 15 harder questions that were not used for tuning. They use everyday words instead of the policy's words, and some sound like HR topics the policy does not cover. An AI assistant (Claude) wrote them after reading the policy, and I ran them. The settings were not changed (`min_score = 0.2`, `top_k = 2`), and no question was removed after seeing the score.

**Overall: 13 of 15 passed the answer check.**

| Question type | Retrieval check (`evaluate.py`) | Answer check (`judge_eval.py`) |
|---|---|---|
| Paraphrase (8) | 7/8 | 6/8 |
| Conditional (2) | 2/2 | 2/2 |
| Off-topic (2) | 2/2 refused by the cutoff | 2/2 refused |
| Near-topic (3) | not scored (all 3 passed the cutoff, so the LLM had to refuse) | 3/3 refused |

| Overall metric | Original questions | Unseen questions |
|---|---|---|
| Correct chunk retrieved (answerable questions) | 20/20 | 9/10 |
| Correct chunk ranked first | 20/20 | 6/10 |
| Faithful answers (answerable questions) | 20/20 | 8/10 |
| Correct answers (answerable questions) | 20/20 | 9/10 |

The two failures:

- **"I left my work phone in a taxi. What should I do?"** Retrieval missed the right section. The policy says "lost company devices" in the IT section, but that section was not in the top 2 (the top result was the Work From Home Policy, score 0.26). The bot replied "I don't know" and did not invent an answer.
- **"I paid RM400 for new glasses. How much of that will the insurance cover?"** The bot gave the right limit, RM200. The judge marked it correct but not faithful, because the answer said RM200 would be covered without mentioning eligibility checks or exclusions. I kept the judge's verdict.

The right section was ranked first for only 6 of 10 questions, so sending the top 2 sections to the LLM matters: 3 more were found at rank 2. Fifteen questions is still a small test, and no question needs two policy sections to answer.

```bash
uv run python evaluate.py --eval-set eval_set_unseen.json
uv run python judge_eval.py --eval-set eval_set_unseen.json
```

### Retrieval experiment: hybrid search and re-ranking

I tested whether three upgrades improve retrieval over plain vector search, using the original 20 answerable questions and the live index (`benchmark_retrieval.py`; each question timed 3 times):

1. **Dense** (the original): MiniLM embeddings, cosine similarity in Pinecone.
2. **BM25 only**: keyword search over the same chunks.
3. **Hybrid**: dense and BM25 results merged with Reciprocal Rank Fusion (RRF).
4. **Hybrid + cross-encoder**: the fused candidates re-scored by `cross-encoder/ms-marco-MiniLM-L-6-v2` (CPU).

| Configuration | Recall@1 | Recall@3 | Recall@5 | MRR | Hit rate (top 2, above cutoff) | Off-topic refused | Mean ms | P95 ms |
|---|---|---|---|---|---|---|---|---|
| 1. Dense (original) | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 3/3 | 477.1 | 931.8 |
| 2. BM25 only | 0.9 | 0.95 | 1.0 | 0.938 | 0.95 (no cutoff) | n/a | 0.1 | 0.1 |
| 3. Hybrid (RRF) | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 3/3 | 675.0 | 1360.1 |
| 4. Hybrid + cross-encoder | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 3/3 | 949.7 | 1444.8 |

**Result: no accuracy gain, and extra latency.** Dense search already found the right chunk first for all 20 questions, so there was nothing left to improve. Hybrid added about 200 ms to the mean and the cross-encoder about 470 ms. BM25 alone was weaker (Recall@1 of 0.9), which is the usual reason hybrid search exists, but dense search did not have that weakness on this document. So the defaults stay as they were: `RETRIEVAL_MODE=dense`, `RERANK=false`.

The cross-encoder's scores are raw values, not 0 to 1. The lowest score for a correct chunk was -7.1 and the highest for an off-topic question was -10.9. They separate, but with only 3 off-topic questions that is too little evidence to set `RERANK_MIN_SCORE`, so it is left off.

**How far to trust this.** The corpus is 15 chunks and the 20 questions are fairly easy (a ceiling effect), so this shows hybrid search is not needed *here*, not that it never helps. Timings come from one run on one laptop and include the network round trip to Pinecone. The 15 unseen questions have not been run through this benchmark yet (`benchmark_retrieval.py --eval-set` accepts the file). A fuller re-test also needs a larger document and questions that mix two topics.

**Design choices in the implementation.**
- The refusal cutoff (`0.2`) still uses cosine similarity. A chunk found only by BM25 gets its cosine computed locally, so no low-relevance chunk reaches the LLM just because it matched a keyword.
- RRF uses only rank positions (`1 / (60 + rank)`), because cosine scores (about 0 to 1) and BM25 scores (0 to 10 or more) are on different scales and cannot be added fairly.
- BM25 is written out in about 25 lines in `hybrid.py` (no extra dependency), and reads its chunks back from Pinecone so both searches use the same ids and text.
- If BM25 or the re-ranker fails, the pipeline logs a warning and falls back to the plain order. A real Pinecone failure still raises, as before.
- The original and fused scores are kept on each result (`dense_score`, `bm25_score`, `rrf_score`, `rerank_score`) for debugging, and the source, heading and page fields used for citations are unchanged.

```bash
uv run python benchmark_retrieval.py     # writes benchmark_results.json and benchmark_results.md
```

## Testing and CI

```bash
uv run pytest
```

117 tests run in a few seconds. They use stand-ins for OpenAI and Pinecone, so they need no API keys, no internet and cost nothing, and every test gets its own temporary database. They cover:

| Area | What is checked |
|---|---|
| Chunking | Sizes, overlap, stable and unique ids |
| Answering | The relevance cutoff, and errors from Pinecone, OpenAI and a missing key |
| API | Input validation, status codes, and that a 503 never leaks internal details |
| Logging | Request ids shared across a request, token counts logged, question text never logged |
| Database | Constraints, cascade delete, upsert, retention, SQL-injection text stored as plain text, migration of an old database |
| Authentication | 401 without a key, 403 on admin endpoints for a normal user, key never in responses or logs, anonymous requests never reach the chatbot |
| Rate limiting | Limit, window, per-client allowance, 429 with `Retry-After` |
| Feedback | Only the asking client can rate; a database failure does not stop an answer |
| Retrieval | BM25 against a hand-calculated score, RRF ranking and de-duplication, cross-encoder re-ranking, empty results, missing metadata, fallbacks when BM25 or the re-ranker fails, low-relevance chunks kept from the LLM, citation fields preserved |
| Benchmark maths | Rank, Recall@k, MRR and P95 on small worked examples |

Key tests were also checked by deliberately breaking the code (for example removing the admin check or the ownership check) to confirm they fail.

GitHub Actions runs two jobs on every push and pull request (see the badge above):

1. **`pytest`** runs the 117 tests.
2. **`docker`** runs only if the tests pass. It builds both images, starts them with fake keys and waits until both are healthy. It then checks that `/ask` returns 401 without a key, that admin endpoints return 403 for a normal user, that the API does not run as root, that no `.env` is in the API image, and that the database is writable.

The `docker` job does not ask a real question, because it has no real OpenAI or Pinecone keys.

## Limitations

- **Small and synthetic.** One 5-page made-up policy and 41 questions in two sets. Results show the pipeline works, not that it generalises to a large real document set.
- **The cutoff was tuned on the same questions it is scored on.** That overstates the result for the original 26 questions. On 15 unseen questions, 13 passed, and the right section was found for 9 of the 10 answerable ones.
- **The judge is an LLM.** It can be wrong or biased, especially when it is the same model family as the chatbot. Its verdicts should be spot-checked by hand.
- **No per-person login.** The API uses keys for applications, not users. Anyone who can open the Streamlit page can ask questions, and they share one rate-limit bucket. Real user accounts (OAuth or single sign-on) are not built.
- **The rate limiter is in memory.** It resets on restart, and several server processes would count separately. Production would use a shared store such as Redis.
- **API keys have no expiry or revocation screen.** They are rotated by changing the environment and restarting.
- **The refusal count is a lower bound.** Only cutoff refusals are recorded as refused. If the LLM itself says "I don't know" for a question that passed the cutoff, it is not counted.
- **Data retention is a function, not a schedule.** `delete_older_than(days)` exists but nothing runs it automatically yet.
- **Runs locally only.** There is no public demo link. It has not been load tested, and the memory figures above are a single reading.
- **Prompt injection is not tested.** The prompt tells the model to use only the policy excerpts, but no test tries to trick it into ignoring that.
- **SQLite needs a persistent disk.** Docker Compose uses a volume for this. Hosts that wipe local files on restart would reset the database.
- **Docker package versions are ranges, not exact pins**, so a later build can install newer versions.
- **Single-turn.** Each question is answered on its own; the conversation history is not sent to the model.
- **English only**, and text PDFs only (scanned images would need OCR).
- **Retrieval is plain vector search by default.** Hybrid search and re-ranking are built and switchable, but they showed no gain on this small, easy question set and add latency, so they are off. Unusual wording can still fall below the cutoff, and the benchmark is too small to say whether hybrid search would help on a larger document.

## Project status

The planned features are built:

- [x] RAG pipeline with source citations
- [x] FastAPI backend with validation and error handling
- [x] Retrieval and LLM-judge evaluation
- [x] Automated tests and CI
- [x] Structured logging, request ids, latency and token usage
- [x] Database for query logs and user feedback
- [x] API-key authentication, admin role and rate limiting
- [x] Hybrid search and re-ranking, benchmarked against the evaluation set (no gain here, so off by default)
- [x] Docker images, Docker Compose and a CI job that builds and checks them

**What I would improve next**

- Test whether hybrid search or re-ranking finds the section missed in the unseen questions, then confirm any change on a new set of questions
- Response caching, with cost and latency measured before and after

**Needed for real company use, but not planned here**

- Online hosting with HTTPS, secrets management and persistent storage
- Per-user login, and API keys that can expire or be revoked

## How this was built

This is a learning project. I built it step by step with guidance from an AI assistant (Claude), and I wrote up and can explain each file and design decision above. The debugging and evaluation work, including the over-refusal bug and the cutoff tuning, was done by running experiments and reading the results.
