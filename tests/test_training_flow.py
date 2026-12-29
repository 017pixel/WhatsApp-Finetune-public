"""Regressionstests fuer Adapter-Speichern, Status-Heartbeat und Hilfe."""

import json
import os
import sys
import time
from pathlib import Path

import pytest

import main_manager
import whatsapp_finetune
from whatsapp_finetune import StatusHeartbeat, build_chat_prompt, ensure_project_venv, save_adapter


class _FakeModel:
    def __init__(self, calls):
        self.calls = calls

    def save_pretrained(self, path):
        self.calls.append(("model", str(path)))


class _FakeTokenizer:
    def __init__(self, calls):
        self.calls = calls

    def save_pretrained(self, path):
        self.calls.append(("tokenizer", str(path)))


class _FakeTrainer:
    def __init__(self, calls):
        self.model = _FakeModel(calls)


def test_save_adapter_speichert_modell_tokenizer_und_config(tmp_path):
    calls = []
    save_adapter(_FakeTrainer(calls), _FakeTokenizer(calls), str(tmp_path), 256)

    adapter_dir = tmp_path / "adapter"
    assert ("model", str(adapter_dir)) in calls
    assert ("tokenizer", str(adapter_dir)) in calls
    config = json.loads((adapter_dir / "finetune_config.json").read_text(encoding="utf-8"))
    assert config["max_seq_length"] == 256
    assert config["base_model"]


def test_status_heartbeat_schreibt_stage_und_stoppt(tmp_path):
    status_path = tmp_path / "training_status.json"
    heartbeat = StatusHeartbeat(str(status_path)).start()
    heartbeat.set_stage("loading_model", progress_pct=5)

    data = json.loads(status_path.read_text(encoding="utf-8"))
    assert data["status"] == "loading_model"
    assert data["progress_pct"] == 5
    assert data["heartbeat_at"]

    heartbeat.stop()
    assert heartbeat._thread is not None
    time.sleep(0.05)
    assert not heartbeat._thread.is_alive()

    heartbeat.set_stage("preparing")
    assert json.loads(status_path.read_text(encoding="utf-8"))["status"] == "preparing"


def test_status_heartbeat_ohne_pfad_ist_noop():
    heartbeat = StatusHeartbeat(None).start()
    heartbeat.set_stage("training")
    heartbeat.stop()
    assert heartbeat._thread is None


def test_is_training_process_lehnt_fremde_pid_ab():
    assert main_manager._is_training_process(999999999) is False


def test_build_chat_prompt_nutzt_trainingsformat():
    prompt = build_chat_prompt([
        {"role": "system", "content": "wird ignoriert"},
        {"role": "user", "content": "Hallo"},
        {"role": "assistant", "content": "ja"},
        {"role": "user", "content": "biste da?"},
    ])
    assert prompt.startswith("<bos><start_of_turn>user\nHallo<end_of_turn>\n")
    assert "<start_of_turn>model\nja<end_of_turn>\n" in prompt
    assert prompt.endswith("<start_of_turn>model\n")
    assert "wird ignoriert" not in prompt


def test_show_help_erklaert_menuepunkte(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _prompt: "")
    main_manager.show_help()
    out = capsys.readouterr().out
    assert "[7]" in out
    assert "Hilfe" in out
    assert "Schnellstart" in out


def _projekt_venv_python():
    return Path(whatsapp_finetune.__file__).resolve().parent / "venv" / "bin" / "python"


def test_ensure_project_venv_opt_out_ohne_wechsel(monkeypatch):
    monkeypatch.setenv("WHATSAPP_FINETUNE_NO_VENV", "1")

    def _fail(*args):
        raise AssertionError("kein Re-Exec erwartet")

    monkeypatch.setattr("os.execv", _fail)
    ensure_project_venv()


def test_ensure_project_venv_kein_wechsel_in_projekt_venv(monkeypatch):
    monkeypatch.delenv("WHATSAPP_FINETUNE_NO_VENV", raising=False)
    venv_dir = str(Path(whatsapp_finetune.__file__).resolve().parent / "venv")
    monkeypatch.setattr(sys, "prefix", venv_dir)

    def _fail(*args):
        raise AssertionError("kein Re-Exec erwartet")

    monkeypatch.setattr("os.execv", _fail)
    ensure_project_venv()


def test_ensure_project_venv_wechselt_bei_defekten_paketen(monkeypatch):
    if os.name == "nt":
        pytest.skip("nur POSIX")
    venv_python = _projekt_venv_python()
    if not venv_python.is_file():
        pytest.skip("kein Projekt-venv vorhanden")
    monkeypatch.delenv("WHATSAPP_FINETUNE_NO_VENV", raising=False)
    monkeypatch.setattr(sys, "prefix", "/usr")
    monkeypatch.setattr(whatsapp_finetune, "_ml_imports_ok", lambda: False)
    calls = []
    monkeypatch.setattr("os.execv", lambda path, argv: calls.append((path, argv)))
    ensure_project_venv()
    assert calls
    assert calls[0][0] == str(venv_python)


def test_ensure_project_venv_bleibt_bei_funktionierendem_python(monkeypatch):
    monkeypatch.delenv("WHATSAPP_FINETUNE_NO_VENV", raising=False)
    monkeypatch.setattr(sys, "prefix", "/usr")
    monkeypatch.setattr(whatsapp_finetune, "_ml_imports_ok", lambda: True)

    def _fail(*args):
        raise AssertionError("kein Re-Exec erwartet")

    monkeypatch.setattr("os.execv", _fail)
    ensure_project_venv()
