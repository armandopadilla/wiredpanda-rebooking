import os
import sys
import tempfile
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Tests use their own working copy, never var/wiredpanda.db
os.environ["WIREDPANDA_DB"] = str(Path(tempfile.mkdtemp()) / "test.db")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402


@pytest.fixture
def client():
    with TestClient(app) as c:
        c.post("/admin/reset")
        yield c


def headers(role="agent", actor="rebooking-agent", key=None):
    return {"X-Role": role, "X-Actor-Id": actor, "Idempotency-Key": key or f"test-{uuid.uuid4()}"}
