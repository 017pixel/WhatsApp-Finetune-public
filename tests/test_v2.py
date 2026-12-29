import json
import zipfile
from pathlib import Path

from benchmark import run_core_benchmark
from main_manager import select_from_list
from whatsapp_finetune import (
    _atomic_write_json,
    build_dataset,
    build_pairs_from_chats,
    filter_media,
    find_latest_checkpoint,
    parse_messages,
    resolve_chat_paths,
)


def _write_chat_zip(directory: Path, name: str, content: str) -> Path:
    path = directory / name
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("_chat.txt", content)
    return path


def test_legacy_whatsapp_format_and_empty_message():
    raw = (
        "01.01.2025, 10:00 - PersonA: Hallo\n"
        "01.01.2025, 10:01 - PersonB:\n"
        "Fortsetzung"
    )
    messages = parse_messages(raw)
    assert len(messages) == 2
    assert messages[0]["sender"] == "PersonA"
    assert messages[1]["text"] == "Fortsetzung"


def test_media_filter_does_not_drop_normal_use_of_word():
    messages = parse_messages(
        "[01.01.25, 10:00:00] PersonA: Das Wort weggelassen steht hier im Satz\n"
        "[01.01.25, 10:01:00] PersonA: Audio weggelassen"
    )
    clean = filter_media(messages)
    assert len(clean) == 1
    assert clean[0]["text"].startswith("Das Wort")


def test_resolve_chat_paths_supports_directories_and_deduplicates(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    first = _write_chat_zip(tmp_path, "one.zip", "")
    second = _write_chat_zip(nested, "two.zip", "")
    paths = resolve_chat_paths([str(tmp_path), str(first), str(tmp_path / "**" / "*.zip")])
    assert paths == sorted({str(first.resolve()), str(second.resolve())})


def test_multi_chat_pairs_do_not_cross_chat_boundaries(tmp_path):
    first = _write_chat_zip(
        tmp_path,
        "one.zip",
        "[01.01.25, 10:00:00] PersonA: Erste Frage\n[01.01.25, 10:01:00] PersonB: Erste Antwort",
    )
    second = _write_chat_zip(
        tmp_path,
        "two.zip",
        "[01.01.25, 11:00:00] PersonA: Zweite Frage\n[01.01.25, 11:01:00] PersonB: Zweite Antwort",
    )
    pairs, stats = build_pairs_from_chats([str(first), str(second)], "PersonB", context_turns=2)
    assert [pair["input"] for pair in pairs] == ["Erste Frage", "Zweite Frage"]
    assert [item["pairs"] for item in stats] == [1, 1]


def test_dataset_is_deduplicated_and_reproducible():
    pairs = [
        {"input": "Frage", "output": "Antwort"},
        {"input": "Frage", "output": "Antwort"},
        {"input": "Noch eine Frage", "output": "Noch eine Antwort"},
    ]
    first = build_dataset(pairs, [{"input": "Allgemein", "output": "Ja"}], general_ratio=0.5, seed=7)
    second = build_dataset(pairs, [{"input": "Allgemein", "output": "Ja"}], general_ratio=0.5, seed=7)
    assert first == second
    flattened = [item["input"] for split in first for item in split]
    assert len(flattened) == len(set(flattened))
    assert len(first[0]) >= 1


def test_latest_checkpoint_ignores_malformed_directories(tmp_path):
    (tmp_path / "checkpoint-2").mkdir()
    (tmp_path / "checkpoint-10").mkdir()
    (tmp_path / "checkpoint-old").mkdir()
    assert find_latest_checkpoint(tmp_path).endswith("checkpoint-10")


def test_atomic_json_write_supports_lists(tmp_path):
    target = tmp_path / "nested" / "status.json"
    _atomic_write_json(target, ["ok", {"step": 1}])
    assert json.loads(target.read_text(encoding="utf-8")) == ["ok", {"step": 1}]


def test_manager_multi_selection_accepts_ranges(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _prompt: "1,3-4")
    assert select_from_list("Chats", ["one", "two", "three", "four"], multi=True) == [0, 2, 3]


def test_core_benchmark_is_gpu_free():
    result = run_core_benchmark()
    assert result["messages"] == 120
    assert result["pairs"] > 0
    assert result["splits"]["train"] >= 1
    assert result["throughput"]["messages_per_second"] > 0


def test_zip_prefers_nested_chat_and_handles_bom(tmp_path):
    from whatsapp_finetune import extract_chat_from_zip

    path = tmp_path / "demo.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("__MACOSX/_chat.txt", "ignore")
        archive.writestr("notes.txt", "ignore")
        archive.writestr("export/_CHAT.TXT", "\ufeff[1.2.2024, 10:00:00] A: Test")
    raw, filename = extract_chat_from_zip(path)
    assert filename == "export/_CHAT.TXT"
    assert parse_messages(raw)[0]["text"] == "Test"


def test_reject_ambiguous_archive(tmp_path):
    import pytest
    from whatsapp_finetune import extract_chat_from_zip

    path = tmp_path / "demo.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("a.txt", "one")
        archive.writestr("b.txt", "two")
    with pytest.raises(ValueError, match="Mehrdeutig"):
        extract_chat_from_zip(path)


def test_limit_before_decompression(tmp_path, monkeypatch):
    import pytest
    import whatsapp_finetune as app

    path = _write_chat_zip(tmp_path, "demo.zip", "1234")
    monkeypatch.setattr(app, "MAX_CHAT_BYTES", 3)
    monkeypatch.setattr(zipfile.ZipFile, "read", lambda *args: pytest.fail("read"))
    with pytest.raises(ValueError, match="Größenlimit"):
        app.extract_chat_from_zip(path)


def test_ambiguous_target_dry_run(tmp_path, monkeypatch):
    import pytest
    import whatsapp_finetune as app

    path = _write_chat_zip(tmp_path, "demo.zip", "[01.01.24, 10:00:00] AB: x\n[01.01.24, 10:01:00] AC: y")
    monkeypatch.setattr("sys.argv", ["cli", "--zip", str(path), "--name", "A", "--dry-run",
                                    "--output", str(tmp_path / "output")])
    monkeypatch.setenv("WHATSAPP_FINETUNE_NO_VENV", "1")
    with pytest.raises(SystemExit, match="eindeutigen"):
        app.main()
