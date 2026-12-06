import pytest
from fastapi.testclient import TestClient

from app import main
from tests.conftest import FakeClient, json_response, make_response, text_block
from tests.test_triage import GOOD


@pytest.fixture
def client(monkeypatch, toolbox):
    monkeypatch.setattr(main, "get_toolbox", lambda: toolbox)
    return TestClient(main.app)


def test_health_and_index(client):
    assert client.get("/health").json()["status"] == "ok"
    page = client.get("/")
    assert page.status_code == 200 and "PartsPilot" in page.text
    assert "x-request-id" in page.headers


def test_parts_endpoint_needs_no_api_key(client, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    r = client.get("/api/parts", params={"year": 2020, "make": "Tesla", "model": "Model 3",
                                         "position": "rear"})
    assert r.status_code == 200
    assert {p["sku"] for p in r.json()["parts"]} == {"NB-P1336", "NB-R1350"}


def test_parts_endpoint_validates_input(client):
    assert client.get("/api/parts", params={"year": 1700, "make": "x", "model": "y"}
                      ).status_code == 422
    assert client.get("/api/parts", params={"year": 2020, "make": "x", "model": "y",
                                            "part_type": "calipers"}).status_code == 422


def test_ai_endpoints_explain_missing_key(client, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    r = client.post("/api/chat", json={"message": "hi"})
    assert r.status_code == 503 and "ANTHROPIC_API_KEY" in r.json()["detail"]


def test_chat_endpoint(client, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    fake = FakeClient([make_response([text_block("Hello! How can I help?")], "end_turn")])
    monkeypatch.setattr(main, "get_client", lambda: fake)
    r = client.post("/api/chat", json={"message": "hi"})
    assert r.status_code == 200
    assert r.json()["answer"] == "Hello! How can I help?"


def test_triage_endpoint(client, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setattr(main, "get_client", lambda: FakeClient([json_response(GOOD)]))
    r = client.post("/api/triage", json={"email": "Where is my order ORD-501776?"})
    assert r.status_code == 200
    assert r.json()["result"]["intent"] == "order_status"


def test_chat_rejects_empty_message(client):
    assert client.post("/api/chat", json={"message": ""}).status_code == 422
