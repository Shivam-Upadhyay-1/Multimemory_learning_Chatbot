"""W2 command check and W4 rule cross-check (cheap second opinion on the extracted type)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from ..schemas import ExtractedRecord


@dataclass
class Command:
    explicit: bool = False
    kind: Optional[str] = None      # remember | instruction | forget | correction
    target: str = ""


_REMEMBER = re.compile(r"^\s*(?:please\s+|can you\s+|could you\s+)?(?:remember|note(?: down)?|save|store|memori[sz]e|"
                       r"don'?t forget|keep in mind)\b(?:\s+that)?[:,]?\s*(.*)", re.I | re.S)
_INSTRUCTION = re.compile(r"\b(from now on|going forward|in (?:the )?future|always|never|whenever|every time)\b", re.I)
_FORGET = re.compile(r"^\s*(?:please\s+)?forget\s+(?:about\s+|that\s+)?(.+)", re.I | re.S)
_CORRECTION = re.compile(r"^\s*(?:no[,.!]?\s+(?:it'?s|it is|my|i)|actually[,]?\s|that'?s (?:wrong|not right|incorrect)|"
                         r"correction[:,]|not\s+\w+[,]?\s+but\b)", re.I)


def detect_command(text: str) -> Command:
    if m := _FORGET.match(text):
        return Command(True, "forget", m.group(1).strip())
    if m := _REMEMBER.match(text):
        return Command(True, "remember", m.group(1).strip())
    if _CORRECTION.match(text):
        return Command(True, "correction", text)
    if _INSTRUCTION.search(text) and re.search(r"\b(you|answer|reply|respond|use|write|call me|give me)\b", text, re.I):
        return Command(True, "instruction", text)
    return Command()


_EPISODIC = re.compile(
    r"\b(yesterday|earlier today|this morning|last (?:night|week|month|time)|ago|we (?:tested|tried|did|ran|had|built)|"
    r"i (?:went|visited|attended|met|tested|tried|ran|finished|started|completed|had)|happened|"
    r"(?:the )?test (?:we|i) (?:did|ran)|event)\b", re.I)
_PROCEDURAL = re.compile(r"\b(from now on|whenever|every time|always (?:answer|reply|respond|use|write)|"
                         r"when i ask|in future)\b", re.I)
_SEMANTIC = re.compile(r"\b(my \w+(?: \w+)? (?:is|are)|i (?:like|love|prefer|hate|dislike|am|work|live)|"
                       r"i'?m (?:a|an|from|thinking))\b", re.I)


def rule_type(text: str) -> Optional[str]:
    if _PROCEDURAL.search(text):
        return "procedural"
    if _EPISODIC.search(text):
        return "episodic"
    if _SEMANTIC.search(text):
        return "semantic"
    return None


def cross_check(rec: ExtractedRecord, user_text: str) -> tuple[bool, str]:
    """Returns (disagrees, note). Disagreement lowers confidence and sets needs_review; it never
    silently overrides the extractor (W4)."""
    guess = rule_type(rec.content) or rule_type(user_text)
    if guess is None or guess == rec.type:
        return False, ""
    # A semantic fact derived from an event is expected; not a disagreement.
    if rec.type == "semantic" and guess == "episodic" and rec.derived_from_index is not None:
        return False, ""
    return True, f"rules suggest {guess}, extractor said {rec.type}"


_SECRET = re.compile(r"(sk-[A-Za-z0-9_\-]{16,}|xai-[A-Za-z0-9]{16,}|gsk_[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16}|"
                     r"\b[A-Fa-f0-9]{32,}\b|\b[A-Za-z0-9+/]{40,}={0,2}|"
                     r"(?:password|passcode|pin|otp)\s*(?:is|:)\s*\S+)", re.I)


def looks_secret(text: str) -> bool:
    return bool(_SECRET.search(text or ""))


_TEMPORARY = re.compile(
    r"\b(right now|at the moment|currently (?:eating|watching|feeling|sitting)|today'?s weather|"
    r"it'?s (?:raining|sunny|hot|cold) (?:today|now|outside)|i'?m (?:hungry|tired|bored|sleepy))\b", re.I)


def looks_temporary(text: str) -> bool:
    """Rule safeguard for retention: information that only matters briefly decays fast."""
    return bool(_TEMPORARY.search(text or ""))
