import pytest
from fastapi.testclient import TestClient

from emotion_retrieval.api import create_app


@pytest.fixture
def client(corpus):
    with TestClient(create_app(corpus)) as client:
        yield client


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "indexed_texts": 8}


def test_classify_returns_a_label_with_evidence(client):
    body = client.post("/classify", json={"text": "thank you", "taxonomy": "emotion"}).json()
    assert body["label"] == "gratitude"
    assert body["neighbours"][0]["label"] == "gratitude"


def test_text_with_no_match_is_flagged(client):
    body = client.post("/classify", json={"text": "zzz qqq"}).json()
    assert body["matched"] is False
    assert body["neighbours"] == []


@pytest.mark.parametrize("payload", [{"text": "   "}, {"text": "hi", "taxonomy": "x"}, {}])
def test_bad_input_is_rejected(client, payload):
    assert client.post("/classify", json=payload).status_code == 422
