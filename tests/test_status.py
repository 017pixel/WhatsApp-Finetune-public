"""Tests fuer Status Screen Helfer und dtype Auswahl."""

import json

import pytest

import main_manager
from whatsapp_finetune import _resolve_dtype




def test_resolve_dtype_ohne_bf16_nimmt_float16():
    torch = pytest.importorskip("torch")
    assert _resolve_dtype(None, False) == torch.float16
    assert _resolve_dtype(False, True) == torch.float16


def test_resolve_dtype_mit_bf16():
    torch = pytest.importorskip("torch")
    assert _resolve_dtype(True, True) == torch.bfloat16
    assert _resolve_dtype(None, True) is None


def test_resolve_dtype_bf16_erzwungen_ohne_support_fehlt():
    pytest.importorskip("torch")
    try:
        _resolve_dtype(True, False)
    except RuntimeError:
        return
    raise AssertionError("RuntimeError erwartet")


def test_effective_status_live_schlaegt_meta(tmp_path):
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    (model_dir / "training_status.json").write_text(json.dumps({"status": "training", "progress_pct": 10}))
    status, live = main_manager._effective_status({"dir": model_dir, "status": "preparing"})
    assert status == "training"
    assert live["progress_pct"] == 10


def test_heartbeat_age_unbekannt_ohne_feld():
    assert main_manager._heartbeat_age({}) is None


def test_render_training_zeigt_debug_zeilen(tmp_path, capsys):
    model_dir = tmp_path / "m"
    (model_dir / "checkpoints").mkdir(parents=True)
    model = {
        "dir": model_dir,
        "name": "demo",
        "status": "training",
        "target_person": "PersonA",
        "stats": {"total_pairs": 100},
        "training_config": {"epochs": 1, "lr": 0.0002, "lora_r": 16, "batch_size": 4, "grad_accum": 4, "max_seq_length": 512},
        "chats_used": ["a.zip", "b.zip"],
    }
    live = {"status": "training", "progress_pct": 25, "current_step": 5, "total_steps": 20}
    main_manager._render_training(model, live, debug=True)
    out = capsys.readouterr().out
    assert "demo" in out
    assert "25%" in out
    assert "Checkpoint" in out
