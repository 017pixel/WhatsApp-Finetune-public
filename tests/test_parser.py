#!/usr/bin/env python3
"""
Tests for WhatsApp chat parser functionality.
Run with: python -m pytest tests/ -v
"""

import os
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Import functions from whatsapp_finetune.py
from whatsapp_finetune import (
    parse_messages,
    filter_media,
    detect_participants,
    build_conversation_pairs,
    format_gemma,
    WHATSAPP_LINE_RE,
)

# ──────────────────────────────────────────────────────────
# Chat Format Parsing
# ──────────────────────────────────────────────────────────

SAMPLE_CHAT = """[01.01.24, 10:00:00] Person A: Teststart
[01.01.24, 10:01:00] Person B: Welche Farbe hat Feld 1?
[01.01.24, 10:02:00] Person A: Blau
[01.01.24, 10:03:00] Person B: Feld 2 auch?
[01.01.24, 10:04:00] Person A: Ja"""

SAMPLE_MULTILINE = """[01.01.24, 10:00:00] Person B: Erste Zeile
Zweite Zeile
Dritte Zeile
[01.01.24, 13:19:00] PersonA: Antwort"""

SAMPLE_MEDIA = """[01.01.24, 14:55:39] Person B: Audio weggelassen
[01.01.24, 14:56:47] Person B: Bild weggelassen
[01.01.24, 14:58:40] PersonA: Normale Nachricht
[01.01.24, 14:59:00] Person B: Auch normal"""


def test_regex_matches_valid_line():
    line = "[01.01.24, 10:00:00] Person A: Teststart"
    match = WHATSAPP_LINE_RE.match(line)
    assert match is not None
    assert match.group(1) == "01.01.24, 10:00:00"
    assert "Person A" in match.group(2)
    assert match.group(3) == "Teststart"


def test_regex_rejects_continuation_line():
    line = "Zweite Zeile"
    match = WHATSAPP_LINE_RE.match(line)
    assert match is None


def test_parse_messages_count():
    messages = parse_messages(SAMPLE_CHAT)
    assert len(messages) == 5


def test_parse_messages_senders():
    messages = parse_messages(SAMPLE_CHAT)
    senders = [m["sender"] for m in messages]
    assert "Person B" in senders
    assert "Person A" in senders


def test_parse_messages_multiline():
    messages = parse_messages(SAMPLE_MULTILINE)
    assert len(messages) == 2
    assert "Zweite Zeile" in messages[0]["text"]
    assert "Dritte Zeile" in messages[0]["text"]


def test_filter_media_removes_media():
    messages = parse_messages(SAMPLE_MEDIA)
    clean = filter_media(messages)
    assert len(clean) == 2
    assert all("weggelassen" not in m["text"].lower() for m in clean)


def test_detect_participants():
    messages = parse_messages(SAMPLE_CHAT)
    participants = detect_participants(messages)
    assert "Person B" in participants
    assert "Person A" in participants


def test_build_conversation_pairs_target():
    messages = parse_messages(SAMPLE_CHAT)
    clean = filter_media(messages)
    pairs = build_conversation_pairs(clean, "Person B")
    assert len(pairs) > 0
    for pair in pairs:
        assert pair["type"] in ("single", "multi")
        assert len(pair["input"]) > 0
        assert len(pair["output"]) > 0


def test_build_conversation_pairs_single_turn():
    messages = parse_messages(SAMPLE_CHAT)
    clean = filter_media(messages)
    pairs = build_conversation_pairs(clean, "Person B")
    single = [p for p in pairs if p["type"] == "single"]
    assert len(single) >= 2


def test_format_gemma_template():
    example = {"input": "Hello", "output": "Hi there"}
    formatted = format_gemma(example)
    assert "<bos>" in formatted
    assert "<start_of_turn>user" in formatted
    assert "Hello<end_of_turn>" in formatted
    assert "<start_of_turn>model" in formatted
    assert "Hi there<end_of_turn>" in formatted


# ──────────────────────────────────────────────────────────
# Integration: ZIP parsing (round trip with actual ZIP)
# ──────────────────────────────────────────────────────────

def test_zip_roundtrip():
    """Test that parsing from a ZIP yields valid pairs."""
    # Create a temporary ZIP with a _chat.txt
    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        with zipfile.ZipFile(tmp_path, "w") as zf:
            zf.writestr("_chat.txt", SAMPLE_CHAT)

        from whatsapp_finetune import extract_chat_from_zip
        raw, filename = extract_chat_from_zip(tmp_path, silent=True)
        assert filename == "_chat.txt"
        assert "Person B" in raw

        messages = parse_messages(raw)
        clean = filter_media(messages)
        participants = detect_participants(clean)
        assert len(participants) == 2
        assert "Person B" in participants

        pairs = build_conversation_pairs(clean, "Person B")
        assert len(pairs) > 0

    finally:
        os.unlink(tmp_path)


# ──────────────────────────────────────────────────────────
# Edge Cases
# ──────────────────────────────────────────────────────────

def test_empty_chat():
    messages = parse_messages("")
    assert messages == []


def test_chat_with_only_media():
    raw = """[01.01.25, 12:00:00] Person A: Bild weggelassen
[01.01.25, 12:01:00] Person B: Audio weggelassen"""
    messages = parse_messages(raw)
    clean = filter_media(messages)
    assert clean == []


def test_no_target_person_returns_empty():
    messages = parse_messages(SAMPLE_CHAT)
    clean = filter_media(messages)
    pairs = build_conversation_pairs(clean, "NichtExistent")
    assert pairs == []


def test_chat_with_unicode_emojis():
    raw = "[01.01.25, 12:00:00] PersonA: Hallo \u00dcberraschung \U0001F600"
    messages = parse_messages(raw)
    assert len(messages) == 1
    assert "\U0001F600" in messages[0]["text"]
    assert "\u00dc" in messages[0]["text"]


def test_parse_messages_preserves_order():
    messages = parse_messages(SAMPLE_CHAT)
    assert messages[0]["text"] == "Teststart"
    assert messages[-1]["text"] == "Ja"
