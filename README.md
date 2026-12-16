# Company Policy Chatbot (RAG)

![Tests](https://github.com/Fahmiridhwan26/AiChatbot/actions/workflows/tests.yml/badge.svg)

A question-answering chatbot that answers employee questions **only from a company policy PDF**, and shows the exact policy sections it used. It refuses questions the policy does not cover instead of making up an answer.

It is built as a **FastAPI backend** with a **Streamlit frontend**, uses **Pinecone** for vector search and **OpenAI** for answer generation, and is measured with a **26-question evaluation set** and an LLM-as-judge.

> **About the data:** the policy document is a synthetic HR manual for a made-up company ("ABC Technologies Sdn. Bhd."), written to resemble a real policy handbook. No real company data is used.

---

## What it does

- Reads a policy PDF, splits it by section, and stores each section as a searchable vector.
- Finds the most relevant sections for a question, and passes only those to the LLM.
- Answers from those sections, and shows which sections (with page and similarity score) were used.
- Says "I don't know." when nothing in the policy matches, without calling the LLM at all.
- For questions where the answer depends on a missing detail (for example "How many days of annual leave do I get?", which depends on years of service), lists every possible answer and says which detail decides it.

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
        U[Streamlit UI<br/>app.py] -->|POST /ask| F[FastAPI<br/>api.py]
        F --> G[llm.py]
        G --> H[retriever.py<br/>embed question, top 2]
        H --> E
        G -->|score >= 0.2| I[OpenAI<br/>gpt-4o-mini]
        G -.->|score < 0.2| J["I don't know."<br/>no LLM call]
        I --> F
        J --> F
        F --> U
    end
```

**Request flow for one question**

1. Streamlit sends `POST /ask` with the question.
2. The API validates the input (3–500 characters).
3. The question is embedded and the 2 closest policy sections are fetched from Pinecone.
4. Sections scoring below the cutoff (`min_score = 0.2`) are dropped. If none remain, the answer is "I don't know." and the LLM is never called.
5. Otherwise the remaining sections and the question go to `gpt-4o-mini`, with instructions to answer only from the excerpts.
6. The API returns the answer, the sources used, and the time taken.

## Project structure

```
.
├── api.py               FastAPI app: /ask and /health, input validation, error mapping
├── app.py               Streamlit chat UI (calls the API over HTTP)
├── llm.py               Retrieval cutoff, prompt, OpenAI call, ChatbotError
├── retriever.py         Embeds the question and queries Pinecone
├── embedder.py          sentence-transformers wrapper (all-MiniLM-L6-v2)
├── store.py             Pinecone client, index name, namespace
├── ingest.py            Load → chunk → embed → upsert (safe to re-run)
├── loader.py            PDF (PyMuPDF) and .txt (LangChain TextLoader) readers
├── chunker.py           Section-aware chunking, overlap, stable chunk ids
├── evaluate.py          Retrieval evaluation against the live index
├── judge_eval.py        End-to-end answer evaluation with an LLM judge
├── debug.py             Step-by-step diagnostic for one question
├── eval_set.json        26 evaluation questions
├── docs/                Source documents
├── tests/               24 pytest tests
└── .github/workflows/   CI: runs the tests on every push
```

## Tech stack

| Part | Choice |
|---|---|
| Backend | FastAPI, Pydantic |
| Frontend | Streamlit |
| Embeddings | `all-MiniLM-L6-v2` (sentence-transformers, 384 dimensions) |
| Vector database | Pinecone (serverless, cosine similarity) |
| LLM | OpenAI `gpt-4o-mini` |
| PDF parsing | PyMuPDF |
| Testing | pytest, GitHub Actions |
| Environment | uv |

## Setup

**Requirements:** Python 3.10–3.13 (the Pinecone SDK is tested on these), an OpenAI API key, a Pinecone API key.

```bash
git clone https://github.com/Fahmiridhwan26/AiChatbot.git
cd AiChatbot
uv sync
```

Create a `.env` file in the project folder (it is git-ignored):

```
OPENAI_API_KEY=your-openai-key
PINECONE_API_KEY=your-pinecone-key
```

Put your PDF (or `.txt` files) in `docs/`, then build the index:

```bash
uv run python ingest.py
```

Start the backend and the frontend in two terminals:

```bash
uv run uvicorn api:app --reload
uv run streamlit run app.py
```

Interactive API docs are at http://localhost:8000/docs.

## API

### `POST /ask`

Request:

```json
{ "question": "What is the annual dental coverage limit?" }
```

Response (example):

```json
{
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

| Status | Meaning |
|---|---|
| 200 | Success. This includes a refusal ("I don't know." with an empty `sources` list). |
| 422 | Invalid request: missing field, wrong type, shorter than 3 or longer than 500 characters. |
| 503 | Pinecone or OpenAI is unavailable. The response is generic; details go to the server log only. |

### `GET /health`

Returns `{"status": "ok"}`. Used to check that the process is alive.

## Design decisions

**PDF parsing with font sizes.** The first PDF library produced one word per line for this document, which destroyed sentences. PyMuPDF rebuilds lines by position and exposes font sizes. A line is treated as a heading if it is at least 1.2× the most common body font size. If no headings are found, the loader falls back to one section per page.

**Chunking by policy section.** Each section is split to at most 1,400 characters with 150 characters of overlap, and the section heading is added to the start of every chunk so a chunk always states what it is about. The current policy produces 15 chunks.

**Idempotent ingestion.** Chunk ids are built from the file name, heading and chunk number (for example `abc-tech-policy-pdf-annual-leave-policy-c0`). Re-running `ingest.py` replaces records instead of duplicating them, and the namespace is cleared first so deleted text cannot linger.

**A relevance cutoff before the LLM.** Results with a cosine score below `0.2` are discarded. Off-topic questions are refused without an LLM call, which also saves cost. The value was chosen from the data: the highest off-topic score was 0.12 and the lowest correct match was 0.26.

**Prompt design for conditional questions.** A strict "answer only from the context, otherwise say I don't know" prompt made the model refuse the annual-leave question, because the policy gives 12, 16 or 20 days depending on years of service. The prompt now tells the model to list every possibility and state which detail decides it, and to refuse only when the topic is not covered at all.

**Errors as exceptions, not strings.** Failures in Pinecone, OpenAI or configuration raise `ChatbotError`. The API turns that into a 503 with a generic message and logs the real cause, so internal details and keys never reach the client.

## Evaluation

Quality is measured, not assumed. `eval_set.json` has 26 questions:

| Type | Count | What it tests |
|---|---|---|
| direct | 11 | Questions worded like the policy |
| paraphrase | 6 | Same meaning, different words ("suspicious email" vs "phishing") |
| conditional | 3 | Answers that depend on a detail the user may not give |
| off_topic | 3 | Nothing in the policy should match |
| near_topic | 3 | HR-sounding but not in the policy (salary, paternity leave, stock options) |

**1. Retrieval evaluation (`evaluate.py`)** checks whether the chunk containing the correct answer is retrieved and scores above the cutoff. It first validates the evaluation set itself: every expected phrase must appear in exactly one chunk, so a typo in the test cannot look like a bot failure.

**2. Answer evaluation (`judge_eval.py`)** sends the chatbot's real answers to a second LLM acting as a judge, which scores each answer for *faithfulness* (only claims supported by the retrieved sources) and *correctness* (matches the policy). Near-topic questions pass only if the bot refuses. The judge runs at temperature 0 and returns JSON.

### Results

Latest run: `min_score = 0.2`, `top_k = 2`, 26 questions.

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

## Testing and CI

```bash
uv run pytest
```

24 unit tests run in about a second. They use stand-ins for OpenAI and Pinecone, so they need no API keys, no internet and cost nothing. They cover chunking and ids, the relevance cutoff, error handling for Pinecone, OpenAI and a missing key, input validation, and the API's status codes, including that a 503 never leaks internal details.

GitHub Actions runs the tests on every push and pull request (see the badge above).

## Limitations

- **Small and synthetic.** One 5-page made-up policy and 26 questions. Results show the pipeline works, not that it generalises to a large real document set.
- **The cutoff was tuned on the same questions it is scored on.** That slightly overstates the result. A fresh set of unseen questions is needed for a fair check.
- **The judge is an LLM.** It can be wrong or biased, especially when it is the same model family as the chatbot. Its verdicts should be spot-checked by hand.
- **Single-turn.** Each question is answered on its own; the conversation history is not sent to the model.
- **English only**, and text PDFs only (scanned images would need OCR).
- **No authentication or rate limiting yet**, so the API should not be exposed publicly.
- **Retrieval is plain vector search.** No keyword matching or re-ranking, so unusual wording can still fall below the cutoff.

## Roadmap

- [x] RAG pipeline with source citations
- [x] FastAPI backend with validation and error handling
- [x] Retrieval and LLM-judge evaluation
- [x] Automated tests and CI
- [ ] Structured logging, request ids, latency and token usage
- [ ] Database for query logs and user feedback
- [ ] API-key authentication and rate limiting
- [ ] Docker and cloud deployment
- [ ] Cost and latency measurements with response caching

## How this was built

This is a learning project. I built it step by step with guidance from an AI assistant (Claude), and I wrote up and can explain each file and design decision above. The debugging and evaluation work, including the over-refusal bug and the cutoff tuning, was done by running experiments and reading the results.
