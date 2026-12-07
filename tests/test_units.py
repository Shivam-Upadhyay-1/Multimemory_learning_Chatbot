"""Normalizer, command detection, query understanding."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from memory.read.query_understanding import QueryUnderstanding
from memory.write.normalizer import basic_key, resolve_time
from memory.write.rules_check import detect_command, looks_secret

REF = datetime(2026, 12, 6, 15, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize("phrase,expected", [
    ("yesterday", "2026-12-05"), ("today", "2026-12-06"), ("3 days ago", "2026-12-03"),
    ("last week", "2026-11-29"), ("2026-11-01", "2026-11-01T00:00:00"), ("last friday", "2026-12-04"),
    ("sometime", None), (None, None),
])
def test_resolve_time(phrase, expected):
    assert resolve_time(phrase, REF) == expected


def test_fact_key_spelling_variants_share_one_key():
    assert basic_key("favourite colour") == basic_key("favorite_color") == basic_key("user_favorite_color") == "favorite_color"


@pytest.mark.parametrize("text,kind", [
    ("Remember that my reference code is QX-4471", "remember"),
    ("From now on, answer code questions in short bullets", "instruction"),
    ("forget my favourite movie", "forget"),
    ("No, it's lavender now", "correction"),
    ("what's the weather like", None),
])
def test_detect_command(text, kind):
    assert detect_command(text).kind == kind


def test_secret_detection():
    assert looks_secret("my key is sk-abcdefghijklmnopqrstu")
    assert looks_secret("password: hunter2")
    assert not looks_secret("my favourite colour is teal")


@pytest.mark.parametrize("q,intent,multiple", [
    ("Recall both events we tested", "enumeration", True),
    ("What is my favourite colour?", "fact_lookup", False),
    ("What did we test yesterday?", "event_recall", False),
    ("What did we test first?", "temporal_compare", False),
    ("hi", "smalltalk", False),
    ("Remember that I like tea", "remember_command", False),
])
def test_tier1_intents(q, intent, multiple):
    p = QueryUnderstanding().tier1(q, REF)
    assert p.intent == intent and p.expects_multiple == multiple


def test_tier1_key_hints_and_history():
    p = QueryUnderstanding().tier1("What was my favourite colour before it changed?", REF)
    assert "favorite_color" in p.fact_key_hints and p.wants_history
