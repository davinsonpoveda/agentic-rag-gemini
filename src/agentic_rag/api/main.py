from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from google.genai import errors

from agentic_rag import __version__
from agentic_rag.api.schemas import (
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SourceOut,
)
from agentic_rag.config import get_settings
from agentic_rag.errors import ConfigurationError, IndexNotReadyError
from agentic_rag.service import AgentService

SNIPPET_CHARS = 240


def get_service(request: Request) -> AgentService:
    return request.app.state.service


def create_app(service: AgentService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or AgentService(get_settings())
        yield

    app = FastAPI(
        title="Agentic RAG",
        version=__version__,
        description="Question answering over your documents with LangGraph and Gemini.",
        lifespan=lifespan,
    )

    @app.exception_handler(ConfigurationError)
    async def configuration_error(_: Request, exc: ConfigurationError):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(errors.APIError)
    async def upstream_error(_: Request, exc: errors.APIError):
        return JSONResponse(
            status_code=502, content={"detail": f"Gemini API error {exc.code}: {exc.message}"}
        )

    @app.get("/health", response_model=HealthResponse)
    def health(svc: AgentService = Depends(get_service)):
        return HealthResponse(status="ok", index_chunks=svc.index_size)

    # Plain ``def`` endpoints: the Gemini SDK is synchronous, so FastAPI runs them in a threadpool
    # instead of blocking the event loop.
    @app.post("/ingest", response_model=IngestResponse)
    def ingest(svc: AgentService = Depends(get_service)):
        stats = svc.reindex()
        return IngestResponse(documents=stats.documents, chunks=stats.chunks)

    @app.post("/query", response_model=QueryResponse)
    def query(body: QueryRequest, svc: AgentService = Depends(get_service)):
        try:
            result = svc.ask(body.question)
        except IndexNotReadyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return QueryResponse(
            answer=result.answer,
            sources=[
                SourceOut(
                    source=s.chunk.source,
                    chunk_id=s.chunk.id,
                    score=round(s.score, 4),
                    snippet=s.chunk.text[:SNIPPET_CHARS],
                )
                for s in result.sources
            ],
            trace=result.trace,
        )

    return app


app = create_app()
