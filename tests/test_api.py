import pytest
from fastapi.testclient import TestClient

from agentic_rag.api.main import create_app
from agentic_rag.errors import ConfigurationError
from agentic_rag.service import AgentService


@pytest.fixture
def service(fake_llm, settings) -> AgentService:
    return AgentService(settings, client=fake_llm)


@pytest.fixture
def client(service):
    with TestClient(create_app(service)) as c:
        yield c


def test_health_reports_empty_index(client):
    assert client.get("/health").json() == {"status": "ok", "index_chunks": 0}


def test_query_before_ingest_returns_409(client):
    response = client.post("/query", json={"question": "Why do cats purr?"})
    assert response.status_code == 409


def test_ingest_then_query(client):
    ingested = client.post("/ingest").json()
    assert ingested == {"documents": 2, "chunks": 2}
    assert client.get("/health").json()["index_chunks"] == 2

    body = client.post("/query", json={"question": "Why do cats purr?"}).json()
    assert body["answer"] == "Grounded answer [1]."
    assert body["sources"][0]["source"] == "cats.md"
    assert body["trace"][0].startswith("route")


@pytest.mark.parametrize("payload", [{}, {"question": ""}, {"question": "x" * 2001}])
def test_invalid_payload_is_rejected(client, payload):
    assert client.post("/query", json=payload).status_code == 422


def test_missing_api_key_is_a_503(settings):
    class BrokenService(AgentService):
        def _get_client(self):
            raise ConfigurationError("GOOGLE_API_KEY is not set")

    with TestClient(create_app(BrokenService(settings))) as c:
        response = c.post("/ingest")
    assert response.status_code == 503
    assert "GOOGLE_API_KEY" in response.json()["detail"]
