# Running and deploying with Docker

The chatbot ships as two container images that start together with Docker Compose:

| Service | Image file | What it runs | Port |
|---|---|---|---|
| `api` | `Dockerfile` | FastAPI backend, embedding model, SQLite database | 8000 |
| `ui` | `Dockerfile.ui` | Streamlit chat page (talks to `api` over HTTP) | 8501 |

Policy ingestion (`ingest.py`) is **not** part of the images. Run it from your own machine once. It writes to Pinecone, which both your machine and the deployed API share.

## Run it locally

Requirements: Docker Desktop (on Windows, with WSL 2).

```bash
cp .env.example .env        # then fill in the real keys (see .env.example)
docker compose up --build
```

The first build takes several minutes because it downloads PyTorch and the embedding model. Later builds reuse the cache.

- Chat page: http://localhost:8501
- API docs: http://localhost:8000/docs

Useful commands:

```bash
docker compose ps                        # are both services "healthy"?
docker compose logs -f api               # live JSON logs from the API
docker compose exec api python -c "import db; print(db.get_stats())"
docker stats                             # memory and CPU use (measure before choosing a host)
docker compose down                      # stop (the database volume is kept)
docker compose down -v                   # stop and DELETE the database volume
```

## Design choices in the images

- **CPU-only PyTorch.** The default wheel carries about 2 GB of GPU libraries that a CPU host cannot use.
- **The embedding model is downloaded while building**, and the container runs with `HF_HUB_OFFLINE=1`. Startup needs no internet and does not depend on a model host being up.
- **A non-root user** (uid 10001) runs the app. A compromised app does not get root inside the container.
- **No secrets in the image.** `.dockerignore` keeps `.env`, tests, documents and data out. Keys arrive as environment variables when the container starts.
- **Only the needed files are copied** into the API image (no loader, no evaluation scripts, no PDF).
- **Logs go to the terminal only** (`LOG_FILE` is empty), where Docker and hosting platforms collect them.
- **One worker.** The rate limiter counts in memory and the model needs RAM, so more workers would multiply both.
- **Health checks** call `/health` (API) and `/_stcore/health` (Streamlit). Compose starts the UI only after the API is healthy.
- **The database lives in a volume** mounted at `/app/data`, so it survives restarts and rebuilds.
- **The UI container only receives `API_KEY`.** The OpenAI and Pinecone keys go to the API container only.

## Choosing a host

Two properties of this app decide the choice: it needs **a disk that survives restarts** (SQLite) and **enough RAM** to hold PyTorch and the embedding model. Measured with `docker stats` on my PC while almost idle: 388.5 MiB for the API and 70.3 MiB for the UI. Use goes up while answering questions, so I would give the API about 1 GB. I chose to run this project locally, so these hosts are options I compared, not where it runs.

| Host | What I checked | Fit |
|---|---|---|
| **Render, free web service** | Spins down after 15 minutes without traffic and takes about a minute to start again. No persistent disk, so local files are lost on redeploy, restart or spin-down. 750 free instance hours a month. The page does not state the RAM. | Fine for a demo link. The database resets, and cold starts are slow because the model must load. |
| **Fly.io** | No free tier for new organisations: a trial of up to 2 hours of machine time or 7 days, and a card is needed to continue. A 1 GB shared machine is listed at $6.70 a month, and volumes at $0.15 per GB a month. | Good technical fit (volumes, containers), at a small monthly cost. |
| Railway, Google Cloud Run, others | Not checked | Look up their current limits and prices before choosing. |

Prices and limits change, so check each provider's pricing page. The Render and Fly.io figures come from their documentation pages as I read them.

A free alternative that still shows the work: run `docker compose up` on your own computer and record a short screen demo for the README.

## Checklist for any host

1. Build from `Dockerfile` (API) and `Dockerfile.ui` (UI), or use the compose file if the host supports it.
2. Set the secrets in the host's secret settings, not in the repository: `OPENAI_API_KEY`, `PINECONE_API_KEY`, `API_KEYS` for the API, and `API_KEY` (the same value as the `streamlit` key) plus `API_URL` (the API's public address) for the UI.
3. Make the host provide **HTTPS**. API keys travel in a header and must not cross plain HTTP.
4. Mount a persistent volume at `/app/data`. If `/app/data` is not writable, the logs show `db_write_failed`. Answers still work, but nothing is saved and feedback fails.
5. Set the health check path to `/health`.
6. If the host sets a `PORT` variable, the containers already use it.
7. Set a monthly usage limit on your OpenAI account, as a second line of protection behind the rate limiter.
8. After deploying: open `/health`, check that `/ask` without a key returns 401, ask a real question, and look at the logs.

## Known gaps

- **Volume permissions on some hosts.** Some platforms mount a new volume as owned by root, and the app runs as a normal user, so it cannot write to it. The fix is a small start-up script that fixes the ownership and then drops privileges. It is not included because it would be untested here.
- **The rate limiter is per process.** It resets when the container restarts.
- **No automatic retention job.** `db.delete_older_than(days)` exists, but nothing schedules it.
