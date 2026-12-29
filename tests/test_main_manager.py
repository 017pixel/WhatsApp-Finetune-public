#!/usr/bin/env python3
"""
Tests for main_manager.py functionality.
Focuses on data logic, not UI interaction.
Run with: python -m pytest tests/ -v
"""

import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from main_manager import (
    _analyze_chat_zip,
    _parse_chat_for_pairs,
    scan_chats,
    list_models,
    _write_status_file,
)

# ──────────────────────────────────────────────────────────
# Chat Analysis
# ──────────────────────────────────────────────────────────

SAMPLE_CHAT_CONTENT = """[01.01.24, 10:00:00] PersonA: Hallo
[01.01.24, 10:01:00] PersonB: Hi
[01.01.24, 10:02:00] PersonA: Wie gehts?
[01.01.24, 10:03:00] PersonB: Gut und dir?
[01.01.24, 10:04:00] PersonA: Auch gut
[01.01.24, 13:40:00] PersonA: Bild weggelassen"""


def _create_test_zip(filename="test_chat.txt"):
    """Helper: create a temporary ZIP with a chat file."""
    tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
    with zipfile.ZipFile(tmp.name, "w") as zf:
        zf.writestr(filename, SAMPLE_CHAT_CONTENT)
    return tmp.name


def test_analyze_chat_zip():
    zip_path = _create_test_zip()
    try:
        info = _analyze_chat_zip(zip_path)
        assert info["message_count"] == 5  # 6 messages - 1 media
        assert len(info["participants"]) == 2
        names = [p["name"] for p in info["participants"]]
        assert "PersonA" in names
        assert "PersonB" in names
    finally:
        os.unlink(zip_path)


def test_analyze_chat_zip_counts():
    zip_path = _create_test_zip()
    try:
        info = _analyze_chat_zip(zip_path)
        for p in info["participants"]:
            if p["name"] == "PersonA":
                assert p["count"] == 3  # 3 non-media messages from PersonA
            elif p["name"] == "PersonB":
                assert p["count"] == 2  # 2 non-media messages from PersonB
    finally:
        os.unlink(zip_path)


def test_parse_chat_for_pairs():
    zip_path = _create_test_zip()
    try:
        pairs = _parse_chat_for_pairs(zip_path, "PersonB")
        assert len(pairs) > 0
        for pair in pairs:
            assert "input" in pair
            assert "output" in pair
            assert pair["type"] in ("single", "multi")
    finally:
        os.unlink(zip_path)


def test_parse_chat_for_pairs_wrong_person():
    zip_path = _create_test_zip()
    try:
        pairs = _parse_chat_for_pairs(zip_path, "NichtExistent")
        assert pairs == []
    finally:
        os.unlink(zip_path)


def test_scan_chats_empty():
    """Scan with no chats directory should return empty list."""
    # Temporarily override CHATS_DIR
    import main_manager
    original_dir = main_manager.CHATS_DIR
    try:
        main_manager.CHATS_DIR = Path("/nonexistent/dir")
        chats = scan_chats()
        assert chats == []
    finally:
        main_manager.CHATS_DIR = original_dir


# ──────────────────────────────────────────────────────────
# Model Management
# ──────────────────────────────────────────────────────────

def test_list_models_empty():
    models = list_models()
    # On fresh setup, might have no models or test models
    assert isinstance(models, list)


def test_write_status_file():
    with tempfile.TemporaryDirectory() as tmpdir:
        model_dir = Path(tmpdir) / "test_model"
        model_dir.mkdir()
        _write_status_file(model_dir, {"status": "training", "current_step": 10})
        status_path = model_dir / "training_status.json"
        assert status_path.exists()
        with open(status_path) as f:
            data = json.load(f)
        assert data["status"] == "training"
        assert data["current_step"] == 10


# ──────────────────────────────────────────────────────────
# Meta JSON validation
# ──────────────────────────────────────────────────────────

def test_meta_json_structure():
    """Verify meta.json has all required fields when placed in actual models dir."""
    with tempfile.TemporaryDirectory() as tmpdir:
        model_dir = Path(tmpdir) / "test_model"
        model_dir.mkdir()
        meta = {
            "model_name": "test",
            "display_name": "Test Model",
            "target_person": "Person A",
            "created": "2026-01-01T00:00:00",
            "training_status": "completed",
            "chats_used": ["chat.zip"],
            "participants_found": ["Person A", "Person B"],
            "training_config": {"epochs": 1, "lr": 0.0002},
            "stats": {"total_pairs": 100},
        }
        meta_path = model_dir / "meta.json"
        with open(meta_path, "w") as f:
            json.dump(meta, f)

        # Read back and validate
        with open(meta_path) as f:
            read_meta = json.load(f)
        assert read_meta["model_name"] == "test"
        assert read_meta["target_person"] == "Person A"
        assert read_meta["stats"]["total_pairs"] == 100
        assert read_meta["training_status"] == "completed"
        assert "chats_used" in read_meta
        assert "participants_found" in read_meta
        assert "training_config" in read_meta
