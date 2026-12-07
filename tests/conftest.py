from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from memory.config import Settings  # noqa: E402
from memory.embedder import HashEmbedder  # noqa: E402
from memory.llm import FakeLLM  # noqa: E402
from memory.schemas import ExtractionResult, LLMQueryPlan  # noqa: E402
from memory.service import MemoryService  # noqa: E402
from memory.store_sqlite import SQLiteStore  # noqa: E402
from memory.vector_index import FakeIndex  # noqa: E402

MARK = "USER'S LATEST MESSAGE:\n"


class ScriptedLLM(FakeLLM):
    """Extraction answers come from a {user message: [records]} script; chat echoes the context."""

    def __init__(self, script: dict[str, list[dict]] | None = None):
        self.script = dict(script or {})
        super().__init__(json_handler=self._json, chat_handler=lambda m: "ok")

    def _json(self, messages, schema):
        if schema is ExtractionResult:
            text = messages[-1]["content"].split(MARK, 1)[-1].strip()
            return ExtractionResult(records=self.script.get(text, []))
        if schema is LLMQueryPlan:
            raise RuntimeError("tier 2 disabled in tests")
        raise RuntimeError(f"unexpected schema {schema}")


def make_settings(tmp_path) -> Settings:
    s = Settings()
    s.paths.db = str(tmp_path / "t.db")
    s.vector.backend = "fake"
    s.read.tier2_enabled = False
    s.write.async_extraction = False
    s.classifier.model_path = str(tmp_path / "models" / "clf.pt")
    s.classifier.enabled = False          # on only in tests/test_classifier_skills.py (torch import is slow)
    s.fast_weights.enabled = False        # on only in tests/test_fast_weights.py
    s.fast_weights.path = str(tmp_path / "models" / "fw.pt")
    s.ranker.path = str(tmp_path / "models" / "ranker.pt")
    s.representation.path = str(tmp_path / "models" / "representation")
    s.retention_learning.path = str(tmp_path / "models" / "retention")
    return s


@pytest.fixture(scope="session")
def st_embedder():
    """Real local model (cached on disk); thresholds in settings.yaml are calibrated for it."""
    try:
        from memory.embedder import SentenceTransformerEmbedder
        return SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
    except Exception as e:  # pragma: no cover
        pytest.skip(f"sentence-transformers model unavailable: {e}")


@pytest.fixture
def make_service(tmp_path, st_embedder):
    created = []

    def _make(script=None, embedder=None):
        s = make_settings(tmp_path)
        store = SQLiteStore(s.paths.db)
        svc = MemoryService(s, llm=ScriptedLLM(script), embedder=embedder or st_embedder,
                            index=FakeIndex(), store=store, start_worker=False)
        created.append(svc)
        return svc

    yield _make
    for svc in created:
        svc.close()


@pytest.fixture
def hash_embedder():
    return HashEmbedder()
