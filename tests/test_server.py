import pytest
from fastapi.testclient import TestClient
from totadiff.completer.server import app


@pytest.fixture
def client():
    return TestClient(app)


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "model_config" in data


def test_metrics_endpoint(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "requests_total" in data
    assert "avg_latency_ms" in data


def test_models_endpoint(client):
    response = client.get("/v1/models")
    assert response.status_code == 200
    data = response.json()
    assert data["object"] == "list"
    assert len(data["data"]) >= 1


def test_native_complete(client):
    payload = {
        "prefix": "def add(a, b):\n    ",
        "suffix": "\n    return result",
        "max_tokens": 8,
        "num_steps": 2,
    }
    response = client.post("/complete", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "completion" in data
    assert "confidence" in data
    assert "latency_ms" in data


def test_openai_completions(client):
    payload = {
        "model": "totadiff",
        "prompt": "<fim_prefix>def add(a, b):\n    <fim_suffix>\n    return result<fim_middle>",
        "max_tokens": 8,
        "temperature": 0.0,
    }
    response = client.post("/v1/completions", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["object"] == "text_completion"
    assert len(data["choices"]) == 1
    assert "text" in data["choices"][0]
    assert "totadiff_meta" in data


def test_openai_completions_streaming(client):
    payload = {
        "model": "totadiff",
        "prompt": "def greet(name):\n    ",
        "suffix": "\n    print(msg)",
        "max_tokens": 8,
        "stream": True,
    }
    response = client.post("/v1/completions", json=payload)
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    lines = response.text.strip().split("\n\n")
    assert any("[DONE]" in line for line in lines)


def test_smart_compose_endpoint(client):
    payload = {
        "prefix": "Hi Team, please find attached the ",
        "suffix": " for your review.",
        "max_tokens": 8,
        "num_steps": 2,
    }
    response = client.post("/api/smart_compose", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "completion" in data
    assert "latency_ms" in data


def test_fill_blanks_endpoint(client):
    payload = {
        "template": "Please [MASK] the attached report.",
        "tokens_per_blank": 4,
        "num_steps": 2,
    }
    response = client.post("/api/fill_blanks", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "filled_text" in data
    assert "infilled_span" in data


def test_denoise_endpoint(client):
    payload = {
        "text": "Please fix ~thiss~ word.",
        "num_steps": 2,
    }
    response = client.post("/api/denoise", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "filled_text" in data or "denoised_text" in data


def test_model_info_endpoint(client):
    response = client.get("/api/model/info")
    assert response.status_code == 200
    data = response.json()
    assert "parameters_total" in data
    assert "device" in data


