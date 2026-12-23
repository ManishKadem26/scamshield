import sqlite3

import pytest
from fastapi.testclient import TestClient

from scamshield.api import create_app

SCAM = (
    "Dear customer your SBI account will be blocked today. Update KYC at http://sbi-kyc-update.xyz"
)


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


def test_scam_is_flagged_with_reasons(client):
    r = client.post("/v1/check", json={"text": SCAM})
    body = r.json()
    assert r.status_code == 200
    assert body["verdict"] == "LIKELY_SCAM"
    assert "brand_misuse" in body["signals"]
    assert any("State Bank of India" in x for x in body["reasons"])


def test_everyday_chat_is_safe(client):
    body = client.post("/v1/check", json={"text": "Are you coming home for dinner tonight?"}).json()
    assert body["verdict"] == "SAFE"


@pytest.mark.parametrize("payload", [{}, {"text": ""}, {"text": "   "}, {"text": 5}])
def test_bad_input_is_rejected(client, payload):
    assert client.post("/v1/check", json=payload).status_code == 422


def test_long_input_is_rejected(client):
    assert client.post("/v1/check", json={"text": "a" * 4001}).status_code == 413
    assert client.post("/v1/check", json={"text": "a" * 200_000}).status_code == 413


def test_rate_limit(client):
    codes = [client.post("/v1/check", json={"text": "hello"}).status_code for _ in range(6)]
    assert codes == [200] * 5 + [429]


def test_api_key_is_enforced_when_set(settings):
    from pydantic import SecretStr

    app = create_app(settings.model_copy(update={"api_key": SecretStr("k")}))
    with TestClient(app) as c:
        assert c.post("/v1/check", json={"text": "hi"}).status_code == 401
        assert (
            c.post("/v1/check", json={"text": "hi"}, headers={"X-API-Key": "k"}).status_code == 200
        )


def test_feedback_and_stats(client):
    check_id = client.post("/v1/check", json={"text": SCAM}).json()["check_id"]
    assert (
        client.post("/v1/feedback", json={"check_id": check_id, "correct": True}).status_code == 204
    )
    assert (
        client.post("/v1/feedback", json={"check_id": "0" * 32, "correct": True}).status_code == 404
    )
    s = client.get("/v1/stats").json()
    assert (s["messages_checked"], s["user_reported_accuracy"]) == (1, 1.0)
    assert "100% of 1 ratings" in client.get("/metrics").text


def test_message_text_is_never_written_to_disk(client, settings):
    client.post("/v1/check", json={"text": SCAM})
    dump = "\n".join(sqlite3.connect(settings.db_path).iterdump())
    assert "sbi-kyc-update" not in dump and "Dear customer" not in dump


def test_openapi_lists_the_endpoint(client):
    assert "/v1/check" in client.get("/openapi.json").json()["paths"]
