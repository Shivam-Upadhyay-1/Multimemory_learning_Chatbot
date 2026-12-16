"""scripts/build_usage_store.py (improvement plan L3 step 5): replay with simulated feedback, offline."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "eval"))

import build_usage_store as bus  # noqa: E402
from conftest import ScriptedLLM  # noqa: E402

NAME = "My name is Ananya Rao."
SCRIPT = {NAME: [dict(type="semantic", content="The user's name is Ananya Rao.", confidence=0.95, importance=0.9,
                      fact_key="user_name", value="Ananya Rao", modality="asserted", cues=["what is my name?"])]}


class Answering(ScriptedLLM):
    """Answers every question with the stored name and cites S:1 (or a wrong name when told to)."""

    def __init__(self, script, wrong=False):
        super().__init__(script)
        self.chat_handler = lambda m: ("Your name is Priya [S:1]." if wrong else "Your name is Ananya [S:1].")


def _run(make_service, wrong):
    from memory.runtime import RagRuntime
    svc = make_service(SCRIPT)
    svc.llm = Answering(SCRIPT, wrong)
    svc.writer.extractor.llm = svc.llm
    rt = RagRuntime(svc, show_citations=True)
    sc = [{"id": "x", "steps": [{"say": NAME}, {"new_session": True},
                                 {"ask": "What is my name?", "expect": {"answer_contains": ["ananya"]}}]}]
    stats = bus.replay(rt, sc, log=lambda m: None)
    kinds = [r[0] for r in svc.store.q("SELECT kind FROM feedback")]
    return stats, kinds


def test_correct_cited_answer_gives_thumbs_up(make_service):
    stats, kinds = _run(make_service, wrong=False)
    assert stats["turns"] == 2 and stats["asks"] == 1 and stats["passed"] == 1 and kinds == ["up"]


def test_wrong_cited_answer_gives_wrong_feedback(make_service):
    stats, kinds = _run(make_service, wrong=True)
    assert stats["passed"] == 0 and kinds == ["wrong"]
