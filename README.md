# Agentic RAG with FastAPI, LangGraph and Gemini

[![CI](https://github.com/davinsonpoveda/agentic-rag-gemini/actions/workflows/ci.yml/badge.svg)](https://github.com/davinsonpoveda/agentic-rag-gemini/actions/workflows/ci.yml)

A small, readable reference implementation of an **agentic RAG** service: it answers questions over
your own documents, but unlike a plain retrieve-then-generate pipeline it *decides* what to do at
runtime. It skips retrieval for small talk, grades the retrieved context, rewrites the query and
retries when the context is irrelevant, and admits when it has no answer.

- **FastAPI** exposes the service (`/query`, `/ingest`, `/health`) with validated schemas.
- **LangGraph** models the agent as a state graph with conditional edges and a retry loop.
- **Gemini** (via the unified `google-genai` SDK) provides embeddings, generation and structured
  output. It runs on the **free tier** with an API key, or on **Vertex AI** with a config switch.
- **No vector database to run**: a tiny numpy cosine-similarity index persisted to disk.

## How the agent works

```mermaid
flowchart TD
    Q([Question]) --> R{route}
    R -- small talk --> D[direct_answer] --> E([Answer])
    R -- needs knowledge --> RT[retrieve]
    RT --> G{grade}
    G -- relevant --> GEN[generate with citations] --> E
    G -- not relevant, retries left --> RW[rewrite query] --> RT
    G -- not relevant, no retries --> FB[fallback: admit no answer] --> E
```

Every response includes a `trace` of the steps taken, so the agent's behaviour is observable
(illustrative response):

```json
{
  "answer": "A conditional edge calls a routing function that inspects the state ... [1]",
  "sources": [{ "source": "langgraph-concepts.md", "chunk_id": "langgraph-concepts.md#1", "score": 0.81, "snippet": "..." }],
  "trace": [
    "route: needs_retrieval=True (technical question)",
    "retrieve: 4 chunks for 'How does LangGraph branch?'",
    "grade: relevant=True (context describes conditional edges)",
    "generate"
  ]
}
```

## Quick start

Requires Python 3.11+.

```powershell
git clone https://github.com/davinsonpoveda/agentic-rag-gemini.git
cd agentic-rag-gemini
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
copy .env.example .env          # Linux/macOS: cp .env.example .env
```

Create a free key at <https://aistudio.google.com/apikey> and put it in `.env` as `GOOGLE_API_KEY`.

```powershell
agentic-rag ingest                                  # index data/docs
agentic-rag ask "How does LangGraph handle loops?"  # ask from the terminal
uvicorn agentic_rag.api.main:app --reload           # or serve the API
```

Open <http://localhost:8000/docs> for the interactive API, or:

```powershell
curl -X POST localhost:8000/ingest
curl -X POST localhost:8000/query -H "content-type: application/json" -d '{"question": "Why does chunk overlap matter?"}'
```

Put your own `.md` / `.txt` files in `data/docs/` (or point `DOCS_DIR` elsewhere) and re-run ingest.

### Vertex AI instead of the free tier

Same code, different client construction:

```
GOOGLE_GENAI_USE_VERTEXAI=true
GOOGLE_CLOUD_PROJECT=my-project
GOOGLE_CLOUD_LOCATION=us-central1
```

Authenticate with `gcloud auth application-default login`.

### Docker

```powershell
docker build -t agentic-rag .
docker run -p 8000:8000 --env-file .env agentic-rag
```

## Project layout

```
src/agentic_rag/
├── api/         FastAPI app and Pydantic schemas
├── graph/       LangGraph: state, prompts, nodes, graph assembly
├── rag/         chunking, loading, vector store, retriever, ingestion
├── llm.py       LLMClient protocol + Gemini implementation (retries, batching)
├── service.py   owns client, index and compiled graph
├── config.py    settings from env / .env
└── cli.py       `agentic-rag ingest | ask`
tests/           offline tests with a fake LLM
data/docs/       sample knowledge base
```

## Design decisions

- **The app depends on a `LLMClient` protocol, not on the SDK.** The graph and RAG code never
  import `google.genai`, so tests inject a deterministic fake and the provider is swappable.
- **Structured output for decisions.** Routing, grading and query rewriting return Pydantic models
  (`response_schema`), not free text to be parsed with regexes.
- **The graph state uses a reducer** (`operator.add`) for `trace`, so each node appends its step.
- **Bounded loops.** `MAX_REWRITES` caps the retry cycle; the `fallback` node gives an honest "I
  don't know" instead of hallucinating.
- **Untrusted context.** Retrieved text is treated as data in the prompts, which mitigates simple
  prompt-injection through documents.
- **Free-tier friendly.** Embedding requests are batched and rate-limit errors (429/5xx) are
  retried with exponential backoff.
- **Sync endpoints on purpose.** The Gemini SDK call is blocking, so endpoints are plain `def` and
  FastAPI runs them in a threadpool.
- **Lazy client.** The API boots and serves `/health` without credentials; a missing key returns a
  clear `503` only when a request needs the model.

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `GOOGLE_API_KEY` | – | Gemini Developer API key (free tier) |
| `GOOGLE_GENAI_USE_VERTEXAI` | `false` | Use Vertex AI instead |
| `GENERATION_MODEL` | `gemini-3.5-flash-lite` | Model used for routing, grading and answers |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Embedding model |
| `EMBEDDING_DIMENSIONS` | `768` | Output dimensionality of the embeddings |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `120` | Chunking in characters |
| `TOP_K` | `4` | Chunks retrieved per search |
| `MAX_REWRITES` | `1` | Query rewrites before giving up |
| `DOCS_DIR` / `INDEX_DIR` | `data/docs` / `data/index` | Source documents and persisted index |

Model names and free-tier quotas change over time; override the defaults via the variables above
if a model is retired.

## Tests

```powershell
pytest -q
ruff check .
```

The suite (chunking, vector store, every branch of the graph, the HTTP API) runs **offline** using a
fake LLM with a hashing-based embedding, so it needs no API key and CI is free. It does not call
Gemini; the Gemini adapter in `llm.py` is intentionally a thin layer around the SDK.

## Possible next steps

- Swap the numpy index for pgvector or Qdrant behind the same interface.
- Streaming responses (`graph.stream`) and conversation memory with a LangGraph checkpointer.
- Hybrid retrieval (BM25 + vectors) and a reranker.
- An evaluation set with retrieval and answer-quality metrics.

## License

MIT
