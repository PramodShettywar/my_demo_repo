"""Shared fixtures. One small but complete platform build backs the API, agent and model tests."""

import pytest
from fastapi.testclient import TestClient

from fraudshield.config import Settings
from fraudshield.data.simulator import SimConfig, simulate
from fraudshield.data.validation import clean


@pytest.fixture(scope="session")
def raw():
    """Dirty simulated feed."""
    return simulate(SimConfig(n_customers=300, n_days=30, seed=7))


@pytest.fixture(scope="session")
def cleaned(raw):
    """Clean, labelled, time-ordered transactions."""
    return clean(raw)[0]


@pytest.fixture(scope="session")
def platform(tmp_path_factory):
    """(settings, report) of a real end-to-end build at small scale."""
    from fraudshield.pipeline import build_platform
    root = tmp_path_factory.mktemp("platform")
    cfg = Settings(_env_file=None, data_dir=root / "data", artifacts_dir=root / "artifacts", reports_dir=root / "reports",
                   frontend_dist=root / "none", n_customers=1000, n_days=60, llm_enabled=False)
    return cfg, build_platform(cfg, log=lambda *_: None)


@pytest.fixture(scope="session")
def client(platform):
    """HTTP client for the running app."""
    from fraudshield.api.main import create_app
    with TestClient(create_app(platform[0])) as c:
        yield c


@pytest.fixture(scope="session")
def alert(client):
    """The highest-probability alert."""
    return client.get("/api/v1/transactions", params={"alerts_only": True, "sort": "probability", "limit": 1}).json()["items"][0]
