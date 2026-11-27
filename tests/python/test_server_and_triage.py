"""Tests for disaster triage priority router and offline FastAPI server."""

from fastapi.testclient import TestClient

from rescueserve.server import create_app
from rescueserve.triage import classify_and_format_prompt


def test_triage_priority_classification():
    crit = classify_and_format_prompt("Patient has severe hemorrhage and no pulse after collapse")
    assert crit.priority_label == "CRITICAL"
    assert crit.domain == "medical_triage"

    urg = classify_and_format_prompt("Hurricane knocked out grid; need diesel generator and insulin cold chain")
    assert urg.priority_label == "URGENT"
    assert urg.domain == "disaster_logistics"

    rout = classify_and_format_prompt("How should we organize weekly clinic supply logs?")
    assert rout.priority_label == "ROUTINE"


def test_offline_fastapi_endpoints():
    app = create_app(kv_dtype="INT4", enable_speculative=True, num_blocks=128)
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["mode"] == "offline"
    assert body["kv_compression_ratio"] > 2.0

    r_chat = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Unconscious trauma patient with severe bleeding"}],
            "max_tokens": 8,
            "temperature": 0.0,
        },
    )
    assert r_chat.status_code == 200
    chat_body = r_chat.json()
    assert chat_body["triage"]["priority"] == "CRITICAL"
    assert chat_body["usage"]["completion_tokens"] == 8

    r_metrics = client.get("/v1/metrics")
    assert r_metrics.status_code == 200
    assert r_metrics.json()["total_decode_tokens"] >= 1
