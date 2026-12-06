"""REST contract: validation, typed errors, batch limits, idempotency."""

import pytest
from fastapi.testclient import TestClient

from illiquid_pricer.api.app import create_app
from illiquid_pricer.pipeline import build_service


@pytest.fixture(scope="module")
def client(cfg, sample_art):
    report = {"sample": sample_art.results, "holdout": sample_art.results, "invariants": []}
    return TestClient(create_app(build_service(sample_art), cfg, report))


def test_health_and_meta(client):
    assert client.get("/api/health").json()["status"] == "ok"
    assert client.get("/api/meta").json()["levels"] == [0.5, 0.8, 0.9, 0.95]


def test_value_is_idempotent(client):
    isin = client.get("/api/instruments?limit=1").json()["items"][0]["isin"]
    a, b = client.post("/api/value", json={"isin": isin}).json(), client.post("/api/value", json={"isin": isin}).json()
    assert a == b and len(a["intervals"]) == 4


@pytest.mark.parametrize(
    "body,code",
    [
        ({}, 422),
        ({"isin": "NOPE"}, 422),
        ({"isin": "X", "instrument": {}}, 422),
        ({"isin": "INE00000S00", "valuation_date": "2099-01-01"}, 422),
        (
            {
                "instrument": {
                    "isin": "A",
                    "issuer_id": "B",
                    "sector": "Moon",
                    "rating": "AA",
                    "coupon": 0.1,
                    "frequency": 2,
                    "issue_date": "2024-01-01",
                    "maturity": "2030-01-01",
                    "outstanding_cr": 10,
                }
            },
            422,
        ),
    ],
)
def test_invalid_requests_rejected_with_typed_errors(client, body, code):
    assert client.post("/api/value", json=body).status_code == code


def test_batch_and_portfolio_aggregation(client):
    items = [{"isin": i["isin"], "notional_cr": 10} for i in client.get("/api/instruments?limit=5").json()["items"]]
    r = client.post("/api/value/batch", json={"items": items}).json()
    p = r["portfolio"]
    assert len(r["items"]) == 5
    assert 0 < p["halfwidth90_independent_cr"] <= p["halfwidth90_comonotone_cr"]


def test_batch_limit(client, cfg):
    n = int(cfg.api["max_batch"]) + 1
    assert client.post("/api/value/batch", json={"items": [{"isin": "INE00000S00"}] * n}).status_code == 413


def test_stress_validation(client):
    assert client.post("/api/stress", json={"sectors": ["Moon"]}).status_code == 422
    assert client.post("/api/stress", json={"crunch": 2}).status_code == 422


def test_stress_never_narrows_relative_to_base(client):
    isin = client.get("/api/instruments?limit=1").json()["items"][0]["isin"]
    r = client.post("/api/stress", json={"widen_bps": 150, "sectors": [], "crunch": 0.5, "isin": isin}).json()
    assert r["shocked"]["calibration"]["drift_inflation"] >= r["base"]["calibration"]["drift_inflation"]
