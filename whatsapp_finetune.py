#!/usr/bin/env python3
"""
whatsapp_finetune.py — WhatsApp Chat → Gemma 4 E2B QLoRA Finetune → Terminal Chat

Ein vollautomatisches Script, das einen WhatsApp .zip Export nimmt,
ein Gemma 4 E2B Modell auf den Schreibstil einer Person fine-tuned,
und danach einen interaktiven Terminal-Chat startet.

Anwendung:
    python whatsapp_finetune.py --zip "chat.zip"
    python whatsapp_finetune.py --zip "chat.zip" --name "Person B"
    python whatsapp_finetune.py --zip "chat.zip" --chat-only
    python whatsapp_finetune.py --zip "chat.zip" --parse-only
"""

import argparse
import glob
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from version import __version__

# ──────────────────────────────────────────────────────────
# SECTION 1: CLI & Dependency Management
# ──────────────────────────────────────────────────────────

MODEL_NAME = "unsloth/gemma-4-E2B-it"
VERSION = __version__
MAX_SEQ_LENGTH = 512
DEFAULT_LORA_R = 16
DEFAULT_LORA_ALPHA = 32
DEFAULT_LR = 2e-4
DEFAULT_EPOCHS = 1
DEFAULT_BATCH_SIZE = 4
DEFAULT_GRAD_ACCUM = 4


def parse_args():
    p = argparse.ArgumentParser(
        description="WhatsApp Chats → Gemma QLoRA Fine-Tuning → Benchmark und Terminal-Chat"
    )
    p.add_argument(
        "--zip",
        dest="zip_paths",
        action="append",
        default=[],
        help="Pfad zu einer WhatsApp-ZIP-Datei. Wiederholbar für mehrere Chats.",
    )
    p.add_argument(
        "--chats",
        dest="chat_paths",
        nargs="+",
        default=None,
        help="Mehrere ZIP-Dateien oder Verzeichnisse in einem Aufruf.",
    )
    p.add_argument("--config", default=None, help="Pfad zur JSON-Trainingskonfiguration (überschreibt CLI-Args)")
    p.add_argument("--name", default=None, help="Name der Person, deren Stil gelernt werden soll")
    p.add_argument("--output", default="./output", help="Ausgabeverzeichnis (Default: ./output)")
    p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help=f"Anzahl Trainingsepochs (Default: {DEFAULT_EPOCHS})")
    p.add_argument("--lr", type=float, default=DEFAULT_LR, help=f"Learning Rate (Default: {DEFAULT_LR})")
    p.add_argument("--lora-r", type=int, default=DEFAULT_LORA_R, help=f"LoRA Rank (Default: {DEFAULT_LORA_R})")
    p.add_argument("--lora-alpha", type=int, default=DEFAULT_LORA_ALPHA, help=f"LoRA Alpha (Default: {DEFAULT_LORA_ALPHA})")
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help=f"Batch Size pro Device (Default: {DEFAULT_BATCH_SIZE})")
    p.add_argument("--grad-accum", type=int, default=DEFAULT_GRAD_ACCUM, help=f"Gradient Accumulation Steps (Default: {DEFAULT_GRAD_ACCUM})")
    p.add_argument("--max-seq-length", type=int, default=MAX_SEQ_LENGTH, help=f"Maximale Sequenzlänge (Default: {MAX_SEQ_LENGTH})")
    p.add_argument("--device", default="auto", help="CUDA Device (auto / cuda:0 / cuda:1)")
    p.add_argument("--chat-only", action="store_true", help="Training überspringen, direkt Chat starten")
    p.add_argument("--parse-only", action="store_true", help="Nur Chat parsen und Dataset erstellen, kein Training")
    p.add_argument("--background", action="store_true", help="Kein interaktiver Input, schreibt Status-Datei für systemd")
    p.add_argument("--no-install", action="store_true", help="Keine automatische pip-Installation")
    p.add_argument("--bf16", action="store_true", default=None, help="bfloat16 erzwingen")
    p.add_argument("--no-bf16", action="store_true", default=None, help="float16 erzwingen (für T4/ältere GPUs)")
    p.add_argument("--context-turns", type=int, default=2, help="Anzahl vorheriger Nachrichten als Kontext")
    p.add_argument("--general-ratio", type=float, default=0.08, help="Anteil allgemeiner deutscher Daten, 0 bis 1")
    p.add_argument("--use-openassistant", action="store_true", help="OpenAssistant-DE optional aus dem Netz laden")
    p.add_argument("--seed", type=int, default=42, help="Seed für reproduzierbare Splits")
    p.add_argument("--save-steps", type=int, default=250, help="Checkpoint-Intervall in Trainingsschritten")
    p.add_argument("--save-total-limit", type=int, default=2, help="Maximale Anzahl gespeicherter Checkpoints")
    p.add_argument("--resume", nargs="?", const="auto", default=None, help="Training aus Checkpoint fortsetzen, optional mit Pfad")
    p.add_argument("--dataloader-workers", type=int, default=0, help="Dataloader-Worker, 0 ist stabiler auf kleinen Systemen")
    p.add_argument("--max-steps", type=int, default=-1, help="Maximale Trainingsschritte, -1 nutzt Epochs")
    p.add_argument("--packing", action=argparse.BooleanOptionalAction, default=True, help="Kurze Beispiele für höheren Durchsatz packen")
    p.add_argument("--dry-run", action="store_true", help="Nur validieren und Dataset-Statistik ausgeben")
    p.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    return p.parse_args()


def _in_project_venv() -> bool:
    """True wenn der Prozess bereits in venv/ des Projekts laeuft."""
    try:
        project_venv = (Path(__file__).resolve().parent / "venv").resolve()
        return Path(sys.prefix).resolve() == project_venv
    except (OSError, RuntimeError):
        return False


def _ml_imports_ok() -> bool:
    """True wenn die ML Pakete im aktuellen Interpreter ladbar sind."""
    try:
        import unsloth  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401
        import peft  # noqa: F401
    except Exception:
        return False
    return True


def ensure_project_venv():
    """Wechselt automatisch in die Projekt-Umgebung, wenn sie existiert.

    Das System-Python enthaelt oft einen inkompatiblen Paket-Mix, waehrend
    venv/ getestet ist. Nur wenn die ML Pakete hier nicht ladbar sind, wird
    der Prozess einmalig mit venv/bin/python neu gestartet. Eine eigene
    funktionierende Umgebung wird nicht angeruehrt.
    Abschaltbar mit WHATSAPP_FINETUNE_NO_VENV=1.
    """
    if os.environ.get("WHATSAPP_FINETUNE_NO_VENV"):
        return
    if os.name == "nt" or _in_project_venv():
        return
    venv_python = Path(__file__).resolve().parent / "venv" / "bin" / "python"
    if not venv_python.is_file():
        return
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        imports_ok = _ml_imports_ok()
    if imports_ok:
        return
    print(f"   Hinweis: Die Pakete in diesem Python sind defekt, wechsle in die Projekt-Umgebung ({venv_python}) ...")
    sys.stdout.flush()
    os.execv(str(venv_python), [str(venv_python), *sys.argv])


def check_and_install_deps(no_install=False, minimal=False):
    if minimal:
        required = {}
    else:
        required = {
            "unsloth": "unsloth",
            "torch": "torch",
            "transformers": "transformers",
            "datasets": "datasets",
            "accelerate": "accelerate",
            "bitsandbytes": "bitsandbytes",
            "trl": "trl",
            "peft": "peft",
        }
    missing = []
    broken = []
    for import_name, pip_name in required.items():
        try:
            __import__(import_name)
        except ImportError:
            missing.append(pip_name)
        except Exception as exc:
            broken.append(f"{pip_name} ({type(exc).__name__}: {exc})")
    if broken:
        print("\n❌  Defekte Pakete (installiert, aber nicht ladbar):")
        for entry in broken:
            print(f"   - {entry}")
        print("   Nutze die Projekt-Umgebung: venv/bin/python")
        print("   Oder installiere die Pakete in einer frischen Umgebung neu.")
        sys.exit(1)
    if missing:
        if no_install:
            print(f"\n❌  Fehlende Pakete: {', '.join(missing)}")
            print("   Bitte installiere sie manuell:")
            print(f"   pip install {' '.join(missing)}")
            sys.exit(1)
        print(f"\n📦  Installiere fehlende Pakete: {', '.join(missing)}")
        pip_cmd = [sys.executable, "-m", "pip", "install", "--quiet", "--break-system-packages", *missing]
        try:
            subprocess.check_call(pip_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print("   ✓ Installation abgeschlossen")
        except subprocess.CalledProcessError:
            # Fallback ohne --break-system-packages (ältere pip)
            try:
                pip_cmd_fallback = [sys.executable, "-m", "pip", "install", "--quiet", *missing]
                subprocess.check_call(pip_cmd_fallback, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                print("   ✓ Installation abgeschlossen")
            except subprocess.CalledProcessError as e:
                print(f"   ❌ pip-Installation fehlgeschlagen: {e}")
                print(f"   Bitte manuell ausführen: pip install {' '.join(missing)}")
                sys.exit(1)


def resolve_chat_paths(values) -> list[str]:
    """Löst ZIP-Dateien, Verzeichnisse und Shell-Globs reproduzierbar auf."""
    if values is None:
        return []
    if isinstance(values, (str, Path)):
        values = [values]

    resolved: dict[str, Path] = {}
    for value in values:
        token = str(value).strip()
        if not token:
            continue
        expanded = os.path.expanduser(token)
        matches = [Path(p) for p in glob.glob(expanded, recursive=True)] if glob.has_magic(expanded) else [Path(expanded)]
        if not matches:
            raise FileNotFoundError(f"Chat-Pfad nicht gefunden: {value}")
        for match in matches:
            if match.is_dir():
                for child in match.rglob("*.zip"):
                    resolved[str(child.resolve())] = child.resolve()
            elif match.is_file() and match.suffix.lower() == ".zip":
                resolved[str(match.resolve())] = match.resolve()
            elif match.exists():
                raise ValueError(f"Kein ZIP-Chat: {match}")
            else:
                raise FileNotFoundError(f"Chat-Pfad nicht gefunden: {match}")

    paths = [str(path) for path in sorted(resolved.values(), key=lambda p: str(p).lower())]
    if not paths:
        raise ValueError("Keine ZIP-Dateien für das Training gefunden.")
    return paths


def validate_training_args(args) -> None:
    """Prüft Parameter früh, bevor Modell und GPU geladen werden."""
    if args.epochs < 1:
        raise ValueError("--epochs muss mindestens 1 sein.")
    if args.lr <= 0:
        raise ValueError("--lr muss größer als 0 sein.")
    if args.batch_size < 1 or args.grad_accum < 1:
        raise ValueError("--batch-size und --grad-accum müssen mindestens 1 sein.")
    if args.max_seq_length < 32:
        raise ValueError("--max-seq-length muss mindestens 32 sein.")
    if not 0 <= args.general_ratio <= 1:
        raise ValueError("--general-ratio muss zwischen 0 und 1 liegen.")
    if args.context_turns < 1:
        raise ValueError("--context-turns muss mindestens 1 sein.")
    if args.save_steps < 1 or args.save_total_limit < 1:
        raise ValueError("--save-steps und --save-total-limit müssen mindestens 1 sein.")
    if args.dataloader_workers < 0:
        raise ValueError("--dataloader-workers darf nicht negativ sein.")
    if args.max_steps == 0 or args.max_steps < -1:
        raise ValueError("--max-steps muss -1 oder größer als 0 sein.")


def _atomic_write_json(path: str | Path, data) -> None:
    """Schreibt JSON atomar, damit Statusdateien nie halb geschrieben sind."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def find_latest_checkpoint(checkpoint_dir: str | Path) -> str | None:
    """Liefert den numerisch letzten gültigen Trainer-Checkpoint."""
    directory = Path(checkpoint_dir)
    candidates = []
    for path in directory.glob("checkpoint-*"):
        if not path.is_dir():
            continue
        match = re.fullmatch(r"checkpoint-(\d+)", path.name)
        if match:
            candidates.append((int(match.group(1)), path))
    if not candidates:
        return None
    return str(max(candidates, key=lambda item: item[0])[1])


def setup_device(device_arg):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(
            "❌  Kein CUDA-Gerät gefunden!\n"
            "   Dieses Script benötigt eine NVIDIA GPU mit CUDA.\n"
            "   Verfügbare Geräte: " + str(torch.cuda.device_count())
        )

    if device_arg == "auto":
        gpu_count = torch.cuda.device_count()
        for i in range(gpu_count):
            props = torch.cuda.get_device_properties(i)
            vram_gb = props.total_memory / (1024 ** 3)
            if vram_gb >= 8:
                device = f"cuda:{i}"
                break
        else:
            device = "cuda:0"
    else:
        device = device_arg

    props = torch.cuda.get_device_properties(device)
    vram_gb = props.total_memory / (1024 ** 3)
    print(f"\n🖥   GPU: {props.name} ({vram_gb:.1f} GB VRAM)")
    print(f"   CUDA: {torch.version.cuda} | PyTorch: {torch.__version__}")

    if vram_gb < 6:
        print("   ⚠  Warnung: Wenig VRAM! Training könnte fehlschlagen.")
        print("      Empfohlen: mindestens 6 GB VRAM.")

    return device


# ──────────────────────────────────────────────────────────
# SECTION 2: WhatsApp Chat Parser
# ──────────────────────────────────────────────────────────

WHATSAPP_LINE_RE = re.compile(
    r'^\u200e?\[(\d{1,2}\.\d{1,2}\.\d{2,4}, \d{2}:\d{2}:\d{2})\]\s+([^:]+):\s?(.*)$'
)
WHATSAPP_LEGACY_LINE_RE = re.compile(
    r'^\u200e?(\d{1,2}[./]\d{1,2}[./]\d{2,4}),\s+(\d{1,2}:\d{2}(?::\d{2})?)\s+-\s+([^:]+):\s?(.*)$'
)
MEDIA_PATTERNS = [
    re.compile(r'^\u200e?(Audio|Bild|Video|Sticker|GIF)(?: weggelassen)?$', re.IGNORECASE),
    re.compile(r'^\u200e?<Anhang>$', re.IGNORECASE),
    re.compile(r'^\u200e?<Nachricht ohne Text(?:, Typ \d+)>$', re.IGNORECASE),
]


MAX_CHAT_BYTES = 128 * 1024 * 1024


def extract_chat_from_zip(zip_path: str, silent: bool = False) -> tuple[str, str]:
    """Extrahiert _chat.txt aus einer WhatsApp .zip Datei. Returns (text, filename)."""
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            texts = [
                entry for entry in zf.infolist()
                if entry.filename.lower().endswith(".txt")
                and "__MACOSX" not in Path(entry.filename).parts
                and not Path(entry.filename).name.startswith("._")
            ]
            preferred = [entry for entry in texts if Path(entry.filename).name.lower() == "_chat.txt"]
            candidates = preferred or texts
            if not candidates:
                raise FileNotFoundError("Keine Chat-Textdatei im ZIP gefunden.")
            if len(candidates) != 1:
                raise ValueError("Mehrdeutiges ZIP. Bitte genau eine Chat-Textdatei exportieren.")
            entry = candidates[0]
            if entry.file_size > MAX_CHAT_BYTES:
                raise ValueError("Chat-Text überschreitet das Größenlimit von 128 MiB.")
            chat_file = entry.filename
            raw = zf.read(entry).decode("utf-8-sig", errors="replace")
            if not silent:
                print(f"   📄 {chat_file} extrahiert ({len(raw):,} Bytes)")
            return raw, chat_file
    except zipfile.BadZipFile:
        raise zipfile.BadZipFile(f"'{zip_path}' ist keine gültige ZIP-Datei.")


def parse_messages(raw_text: str) -> list[dict]:
    """Parst WhatsApp-Chat-Zeilen in strukturierte Nachrichten."""
    messages = []
    for line in raw_text.removeprefix("\ufeff").split("\n"):
        line = line.strip()
        if not line:
            continue
        m = WHATSAPP_LINE_RE.match(line)
        if m:
            timestamp, sender, text = m.groups()
        else:
            legacy = WHATSAPP_LEGACY_LINE_RE.match(line)
            if not legacy:
                if messages and not line.startswith("["):
                    previous = messages[-1]["text"]
                    messages[-1]["text"] = f"{previous}\n{line}" if previous else line
                continue
            date, clock, sender, text = legacy.groups()
            timestamp = f"{date}, {clock}"
        messages.append({
            "time": timestamp,
            "sender": sender.strip(),
            "text": text.strip(),
        })
    return messages


def filter_media(messages: list[dict]) -> list[dict]:
    """Filtert Medien-Nachrichten ('Audio weggelassen' etc.)."""
    return [
        m for m in messages
        if m.get("text", "").strip() and not any(p.search(m["text"].strip()) for p in MEDIA_PATTERNS)
    ]


def detect_participants(messages: list[dict]) -> list[str]:
    """Erkennt alle Chat-Teilnehmer, sortiert nach Nachrichtenanzahl."""
    from collections import Counter
    counts = Counter(m["sender"] for m in messages)
    return [name for name, _ in counts.most_common()]


def select_participant(participants: list[str]) -> str:
    """Lässt den User die Ziel-Person interaktiv auswählen."""
    print("\n👥  Teilnehmer gefunden:")
    for i, name in enumerate(participants):
        print(f"   [{i+1}] {name}")
    while True:
        try:
            choice = input(f"\n   Wähle die Person, deren Stil gelernt werden soll (1-{len(participants)}): ").strip()
            idx = int(choice) - 1
            if 0 <= idx < len(participants):
                return participants[idx]
        except (ValueError, IndexError):
            pass
        print(f"   Bitte eine Zahl zwischen 1 und {len(participants)} eingeben.")


def build_conversation_pairs(
    messages: list[dict],
    target_name: str,
    context_turns: int = 2,
) -> list[dict]:
    """
    Baut Trainings-Paare aus dem Chat:
    - Single-Turn: vorherige Nicht-Target-Nachricht → Target-Antwort
    - Multi-Turn: N vorherige Nachrichten (Kontext) → Target-Antwort

    Returns list of dicts with 'input' and 'output' keys.
    """
    # Finde den anderen Teilnehmer
    from collections import Counter

    sender_counts = Counter(m["sender"] for m in messages)
    other_name = next(
        (name for name, _ in sender_counts.most_common() if name != target_name),
        "User",
    )

    pairs = []

    # Single-Turn: direkte Vorgänger-Nachricht → Antwort
    for i in range(len(messages) - 1):
        if messages[i]["sender"] != target_name and messages[i + 1]["sender"] == target_name:
            pairs.append({
                "input": messages[i]["text"],
                "output": messages[i + 1]["text"],
                "type": "single",
            })

    # Multi-Turn: vorherige Nachrichten als Kontext → PersonB-Antwort
    for i in range(len(messages) - context_turns):
        if messages[i + context_turns]["sender"] != target_name:
            continue
        window = messages[i : i + context_turns + 1]
        context_texts = []
        for msg in window[:-1]:
            role = "You" if msg["sender"] == target_name else other_name
            context_texts.append(f"{role}: {msg['text']}")
        context = "\n".join(context_texts)
        pairs.append({
            "input": context,
            "output": window[-1]["text"],
            "type": "multi",
        })

    return pairs


def print_chat_stats(messages, pairs, target_name):
    """Druckt Chat-Statistiken."""
    from collections import Counter
    counts = Counter()
    lengths = Counter()
    for message in messages:
        sender = message["sender"]
        counts[sender] += 1
        lengths[sender] += len(message["text"])
    other_name = next((name for name, _ in counts.most_common() if name != target_name), "?")

    print("\n📊  Chat-Statistiken:")
    print(f"   Nachrichten gesamt:  {len(messages):,}")
    for name, count in counts.most_common():
        avg_len = lengths[name] / count
        marker = " ← Ziel" if name == target_name else ""
        print(f"   {name}: {count:,} (Ø {avg_len:.0f} Zeichen){marker}")
    print(f"   Trainings-Paare:     {len(pairs):,}")
    single = sum(1 for p in pairs if p["type"] == "single")
    multi = sum(1 for p in pairs if p["type"] == "multi")
    print(f"   Davon Single-Turn:   {single:,}")
    print(f"   Davon Multi-Turn:    {multi:,}")
    print(f"   Andere Person:       {other_name}")


def parse_chat_files(chat_paths: list[str], silent: bool = True) -> list[dict]:
    """Liest mehrere Chats getrennt ein, damit keine Paare über Chatgrenzen entstehen."""
    parsed = []
    for chat_path in resolve_chat_paths(chat_paths):
        raw_text, chat_file = extract_chat_from_zip(chat_path, silent=silent)
        messages = parse_messages(raw_text)
        parsed.append({
            "path": chat_path,
            "chat_file": chat_file,
            "messages": messages,
            "clean_messages": filter_media(messages),
        })
    return parsed


def build_pairs_from_chats(
    chat_paths: list[str],
    target_name: str,
    context_turns: int = 2,
) -> tuple[list[dict], list[dict]]:
    """Baut Paare pro ZIP und liefert Paare sowie Chat-Statistiken zurück."""
    all_pairs = []
    stats = []
    for chat in parse_chat_files(chat_paths):
        clean_messages = chat["clean_messages"]
        pairs = build_conversation_pairs(clean_messages, target_name, context_turns=context_turns)
        all_pairs.extend(pairs)
        stats.append({
            "path": chat["path"],
            "filename": Path(chat["path"]).name,
            "messages": len(chat["messages"]),
            "clean_messages": len(clean_messages),
            "pairs": len(pairs),
            "target_messages": sum(1 for message in clean_messages if message["sender"] == target_name),
        })
    return all_pairs, stats


# ──────────────────────────────────────────────────────────
# SECTION 3: Dataset Builder
# ──────────────────────────────────────────────────────────

GEMMA_CHAT_TEMPLATE = (
    "<bos><start_of_turn>user\n{input}<end_of_turn>\n"
    "<start_of_turn>model\n{output}<end_of_turn>"
)


def load_openassistant_de(max_samples: int = 100, cache_path: str | Path | None = None) -> list[dict]:
    """
    Lädt deutsche Konversationen aus OpenAssistant für den Anti-Forgetting Mix.
    Filtert auf Nachrichten mit positiven Bewertungen.
    """
    if cache_path:
        cache = Path(cache_path)
        if cache.exists():
            try:
                cached = json.loads(cache.read_text(encoding="utf-8"))
                if isinstance(cached, list):
                    print(f"   ✓ {len(cached)} OpenAssistant-DE-Paare aus Cache geladen")
                    return cached[:max_samples]
            except (OSError, json.JSONDecodeError):
                pass

    try:
        from datasets import load_dataset
        print("   📥  Lade OpenAssistant-DE...")
        ds = load_dataset("OpenAssistant/oasst1", split="train", streaming=True)

        # Filtere deutsche Nachrichten
        de_messages = []
        for msg in ds:
            if msg.get("lang") == "de" and msg["text"].strip():
                de_messages.append(msg)
            if len(de_messages) >= max_samples * 10:
                break

        if not de_messages:
            print("   ⚠  Keine deutschen OpenAssistant-Nachrichten gefunden, verwende Fallback.")
            return get_german_fallback()

        # Gruppiere in Konversations-Bäume (parent_id)
        msg_by_id = {m["message_id"]: m for m in de_messages}
        pairs = []
        for msg in de_messages:
            parent_id = msg.get("parent_id")
            if parent_id and parent_id in msg_by_id:
                parent = msg_by_id[parent_id]
                pairs.append({
                    "input": parent["text"],
                    "output": msg["text"],
                })

        if len(pairs) > max_samples:
            import random
            random.Random(42).shuffle(pairs)
            pairs = pairs[:max_samples]

        print(f"   ✓ {len(pairs)} deutsche OpenAssistant-Paare geladen")
        if cache_path:
            _atomic_write_json(cache_path, pairs)
        return pairs

    except Exception as e:
        print(f"   ⚠  OpenAssistant-Download fehlgeschlagen ({e}), verwende Fallback.")
        return get_german_fallback()


def get_german_fallback() -> list[dict]:
    """Fallback: Hardgecodete deutsche Frage-Antwort-Paare."""
    return [
        {"input": "Was ist die Hauptstadt von Deutschland?", "output": "Die Hauptstadt von Deutschland ist Berlin."},
        {"input": "Wie viele Bundesländer hat Deutschland?", "output": "Deutschland hat 16 Bundesländer."},
        {"input": "Wann war der Mauerfall?", "output": "Die Berliner Mauer fiel am 9. November 1989."},
        {"input": "Was ist die deutsche Nationalhymne?", "output": "Das Deutschlandlied, die dritte Strophe ist die Nationalhymne."},
        {"input": "Nenne drei deutsche Flüsse.", "output": "Rhein, Donau und Elbe."},
        {"input": "Wer war Johann Wolfgang von Goethe?", "output": "Goethe war einer der bedeutendsten deutschen Dichter und Schriftsteller."},
        {"input": "Was bedeutet 'Schadenfreude'?", "output": "Schadenfreude ist die Freude über das Unglück anderer."},
        {"input": "Wie heißt das höchste Gebäude der Welt?", "output": "Der Burj Khalifa in Dubai ist mit 828 Metern das höchste Gebäude der Welt."},
        {"input": "Kannst du mir helfen?", "output": "Klar, was brauchst du?"},
        {"input": "Danke für deine Hilfe!", "output": "Gerne, kein Problem!"},
        {"input": "Welche Programmiersprache ist am beliebtesten?", "output": "Python und JavaScript sind aktuell die beliebtesten Programmiersprachen."},
        {"input": "Was ist der Unterschied zwischen Wetter und Klima?", "output": "Wetter ist kurzfristig, Klima beschreibt langfristige Wetter-Muster über Jahrzehnte."},
        {"input": "Erkläre den Treibhauseffekt kurz.", "output": "Treibhausgase in der Atmosphäre halten Wärme zurück, was die Erde erwärmt."},
    ]


def build_dataset(
    chat_pairs: list[dict],
    general_de_pairs: list[dict],
    general_ratio: float = 0.08,
    seed: int = 42,
    verbose: bool = True,
) -> tuple:
    """Erstellt Train/Val/Test Split mit General-DE-Mix."""
    import random

    seen = set()
    all_pairs = []
    for pair in chat_pairs:
        key = (pair.get("input", "").strip(), pair.get("output", "").strip())
        if not key[0] or not key[1] or key in seen:
            continue
        seen.add(key)
        all_pairs.append({**pair, "input": key[0], "output": key[1]})

    # Mische General-DE-Paare ein
    num_general = int(len(all_pairs) * general_ratio / max(1 - general_ratio, 1e-9))
    mixed = []
    for pair in general_de_pairs:
        key = (pair.get("input", "").strip(), pair.get("output", "").strip())
        if len(mixed) >= num_general:
            break
        if not key[0] or not key[1] or key in seen:
            continue
        seen.add(key)
        mixed.append({**pair, "input": key[0], "output": key[1]})
    all_pairs.extend(mixed)

    random.Random(seed).shuffle(all_pairs)

    n = len(all_pairs)
    if n == 0:
        raise ValueError("Dataset ist leer. Es wurden keine gültigen Trainings-Paare gefunden.")
    train_end = min(n, max(1, int(n * 0.8)))
    val_end = min(n, max(train_end, int(n * 0.9)))

    if verbose:
        share = len(mixed) / n * 100
        print("\n📊  Dataset:")
        print(f"   Chat-Paare:          {len(chat_pairs):,}")
        print(f"   General-DE-Mix:      {len(mixed):,} ({share:.1f}% der Gesamtdaten)")
        print(f"   Gesamt:              {n:,}")
        print(f"   Train:               {train_end:,}")
        print(f"   Val:                 {val_end - train_end:,}")
        print(f"   Test:                {n - val_end:,}")

    return (
        all_pairs[:train_end],
        all_pairs[train_end:val_end],
        all_pairs[val_end:],
    )


def format_gemma(example: dict) -> str:
    """Formatiert ein Beispiel im Gemma Chat Template."""
    return GEMMA_CHAT_TEMPLATE.format(
        input=example["input"],
        output=example["output"],
    )


def save_dataset(split_data: dict, output_dir: str):
    """Speichert das Dataset als JSONL-Dateien."""
    dataset_dir = Path(output_dir) / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    for split_name, pairs in split_data.items():
        filepath = dataset_dir / f"{split_name}.jsonl"
        print(f"   💾  Speichere {filepath} ({len(pairs)} Einträge)")
        fd, tmp_name = tempfile.mkstemp(prefix=f".{filepath.name}.", dir=dataset_dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                for pair in pairs:
                    f.write(json.dumps({"text": format_gemma(pair)}, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, filepath)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    # Speichere Chat-Statistiken
    stats_path = dataset_dir / "stats.json"
    _atomic_write_json(stats_path, {
        "total_pairs": sum(len(v) for v in split_data.values()),
        "splits": {k: len(v) for k, v in split_data.items()},
        "model": MODEL_NAME,
        "template": "gemma_chat",
        "created": datetime.now(timezone.utc).isoformat(),
    })


# ──────────────────────────────────────────────────────────
# SECTION 4: Unsloth Training
# ──────────────────────────────────────────────────────────

def _resolve_dtype(use_bf16: bool | None, bf16_supported: bool):
    """Bestimmt den Lade-dtype. Auf GPUs ohne bf16 immer float16, nie None.

    Ein nachtraegliches model.to() ist bei 4-bit Modellen verboten und stuerzt
    ab, deshalb muss der dtype schon beim Laden gesetzt sein.
    """
    import torch

    if use_bf16 is True:
        if not bf16_supported:
            raise RuntimeError("bfloat16 wurde angefordert, wird von dieser GPU aber nicht unterstützt.")
        return torch.bfloat16
    if use_bf16 is False:
        return torch.float16
    if not bf16_supported:
        return torch.float16
    return None


def load_model_and_tokenizer(device: str, use_bf16: bool | None, max_seq_length: int = MAX_SEQ_LENGTH):
    """Lädt Gemma 4 E2B via Unsloth mit 4-bit QLoRA."""
    from unsloth import FastLanguageModel
    import torch

    bf16_supported = torch.cuda.is_bf16_supported()
    dtype = _resolve_dtype(use_bf16, bf16_supported)

    print(f"\n🧠  Lade Modell: {MODEL_NAME}")
    if dtype is not None and not bf16_supported:
        print("   ⚠  bfloat16 nicht unterstützt → lade direkt mit float16")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=max_seq_length,
        dtype=dtype,
        load_in_4bit=True,
    )

    return model, tokenizer


def setup_lora(model, r: int = DEFAULT_LORA_R, alpha: int = DEFAULT_LORA_ALPHA):
    """Konfiguriert LoRA-Adapter für das Modell."""
    from unsloth import FastLanguageModel

    model = FastLanguageModel.get_peft_model(
        model,
        r=r,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=alpha,
        lora_dropout=0.05,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"   LoRA r={r}, alpha={alpha}, all-linear")
    print(f"   Trainierbare Parameter: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

    return model


def train_model(
    model,
    tokenizer,
    train_data: list[dict],
    val_data: list[dict],
    output_dir: str,
    args,
    status_path: str = None,
    heartbeat=None,
):
    """Führt ein checkpointbares QLoRA-Training mit mehreren TRL-Versionen aus."""
    from trl import SFTTrainer
    try:
        from trl import SFTConfig
    except ImportError:
        SFTConfig = None
    from transformers import TrainerCallback, TrainingArguments
    from datasets import Dataset
    import math
    import torch

    if not train_data:
        raise ValueError("Keine Trainingsdaten vorhanden.")

    train_ds = Dataset.from_list([{"text": format_gemma(p)} for p in train_data])
    val_ds = Dataset.from_list([{"text": format_gemma(p)} for p in val_data]) if val_data else None

    effective_bs = args.batch_size * args.grad_accum
    steps_per_epoch = max(1, math.ceil(len(train_ds) / effective_bs))
    total_steps = args.max_steps if getattr(args, "max_steps", -1) > 0 else steps_per_epoch * args.epochs
    checkpoint_dir = Path(output_dir) / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print("\n⚙   Training:")
    print(f"   Batch Size:          {args.batch_size} × {args.grad_accum} = eff. {effective_bs}")
    print(f"   Epochs:              {args.epochs}")
    print(f"   Steps/Epoch:         ~{steps_per_epoch}")
    print(f"   Total Steps:         ~{total_steps}")
    print(f"   Learning Rate:       {args.lr}")
    print(f"   Max Seq Length:      {args.max_seq_length}")
    print(f"   Checkpoints:         alle {args.save_steps} Schritte, max. {args.save_total_limit}\n")

    requested_resume = getattr(args, "resume", None)
    resume_checkpoint = None
    if requested_resume:
        resume_checkpoint = (
            find_latest_checkpoint(checkpoint_dir)
            if requested_resume == "auto"
            else str(Path(requested_resume).expanduser())
        )
        if not resume_checkpoint or not Path(resume_checkpoint).is_dir():
            if requested_resume == "auto":
                print("   Kein Checkpoint vorhanden, starte neu.")
                resume_checkpoint = None
            else:
                raise FileNotFoundError("Kein gültiger Checkpoint zum Fortsetzen gefunden.")
        else:
            print(f"   Fortsetzen aus:     {resume_checkpoint}")

    training_start = time.time()

    def write_progress(status: str, state=None, logs=None, checkpoint=None):
        if not status_path:
            return
        logs = logs or {}
        global_step = int(getattr(state, "global_step", 0)) if state else 0
        max_steps = int(getattr(state, "max_steps", total_steps) or total_steps)
        progress = min(1.0, global_step / max(1, max_steps))
        elapsed = time.time() - training_start
        eta = (elapsed / progress) * (1 - progress) if progress > 0 else 0
        payload = {
            "status": status,
            "current_step": global_step,
            "total_steps": max_steps,
            "current_loss": float(logs["loss"]) if logs.get("loss") is not None else None,
            "eval_loss": float(logs["eval_loss"]) if logs.get("eval_loss") is not None else None,
            "elapsed_seconds": int(elapsed),
            "eta_seconds": int(eta),
            "progress_pct": round(progress * 100, 1),
            "checkpoint": checkpoint,
            "heartbeat_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            _atomic_write_json(status_path, payload)
        except OSError:
            pass

    class StatusCallback(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            # Die Vorbereitung ist vorbei, ab jetzt schreibt der Trainer den Status.
            if heartbeat is not None:
                heartbeat.stop()
            write_progress("training", state)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs:
                write_progress("training", state, logs)

        def on_save(self, args, state, control, **kwargs):
            write_progress("checkpointing", state, checkpoint=str(checkpoint_dir / f"checkpoint-{state.global_step}"))

        def on_train_end(self, args, state, control, **kwargs):
            write_progress("finishing", state)

    bf16_supported = torch.cuda.is_bf16_supported()
    if getattr(args, "bf16", None) and not bf16_supported:
        raise RuntimeError("--bf16 wurde angefordert, wird von dieser GPU aber nicht unterstützt.")

    training_kwargs = {
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "num_train_epochs": args.epochs,
        "learning_rate": args.lr,
        "warmup_steps": max(1, int(total_steps * 0.1)),
        "lr_scheduler_type": "cosine",
        "optim": "adamw_8bit",
        "logging_steps": max(1, min(50, steps_per_epoch // 10 or 1)),
        "eval_steps": max(1, min(100, steps_per_epoch // 5 or 1)),
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "save_total_limit": args.save_total_limit,
        "output_dir": str(checkpoint_dir),
        "report_to": "none",
        "bf16": bf16_supported,
        "fp16": not bf16_supported,
        "seed": getattr(args, "seed", 42),
        "data_seed": getattr(args, "seed", 42),
        "dataloader_num_workers": getattr(args, "dataloader_workers", 0),
        "remove_unused_columns": False,
        "save_safetensors": True,
    }
    if getattr(args, "max_steps", -1) > 0:
        training_kwargs["max_steps"] = args.max_steps
    args_class = SFTConfig or TrainingArguments
    supported_training = inspect.signature(args_class).parameters
    strategy_key = "eval_strategy" if "eval_strategy" in supported_training else "evaluation_strategy"
    training_kwargs[strategy_key] = "steps" if val_ds is not None else "no"
    if SFTConfig:
        training_kwargs["dataset_text_field"] = "text"
        training_kwargs["packing"] = getattr(args, "packing", True)
        if "max_length" in supported_training:
            training_kwargs["max_length"] = args.max_seq_length
        elif "max_seq_length" in supported_training:
            training_kwargs["max_seq_length"] = args.max_seq_length
    training_kwargs = {key: value for key, value in training_kwargs.items() if key in supported_training}
    training_args = args_class(**training_kwargs)

    trainer_kwargs = {
        "model": model,
        "train_dataset": train_ds,
        "args": training_args,
    }
    if val_ds is not None:
        trainer_kwargs["eval_dataset"] = val_ds
    trainer_signature = inspect.signature(SFTTrainer.__init__).parameters
    if "processing_class" in trainer_signature:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_signature:
        trainer_kwargs["tokenizer"] = tokenizer
    if not SFTConfig and "max_length" in trainer_signature:
        trainer_kwargs["max_length"] = args.max_seq_length
    elif not SFTConfig and "max_seq_length" in trainer_signature:
        trainer_kwargs["max_seq_length"] = args.max_seq_length
    if not SFTConfig and "dataset_text_field" in trainer_signature:
        trainer_kwargs["dataset_text_field"] = "text"
    if not SFTConfig and "packing" in trainer_signature:
        trainer_kwargs["packing"] = getattr(args, "packing", True)

    trainer = SFTTrainer(**trainer_kwargs)
    trainer.add_callback(StatusCallback())

    print("   Starte Training...\n")
    if resume_checkpoint:
        trainer.train(resume_from_checkpoint=resume_checkpoint)
    else:
        trainer.train()
    return trainer


def save_adapter(trainer, tokenizer, output_dir: str, max_seq_length: int = MAX_SEQ_LENGTH):
    """Speichert den LoRA-Adapter inklusive Tokenizer."""
    adapter_dir = Path(output_dir) / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    # Speichere Config für späteres Nachladen
    config = {
        "base_model": MODEL_NAME,
        "max_seq_length": max_seq_length,
        "created": datetime.now(timezone.utc).isoformat(),
        "tool_version": VERSION,
    }
    _atomic_write_json(adapter_dir / "finetune_config.json", config)

    print(f"\n💾  Adapter gespeichert: {adapter_dir.resolve()}")


# ──────────────────────────────────────────────────────────
# SECTION 5: Terminal Chat Interface
# ──────────────────────────────────────────────────────────

def _text_tokenizer(tokenizer):
    """Liefert den reinen Text-Tokenizer, auch wenn ein Processor vorliegt."""
    return getattr(tokenizer, "tokenizer", tokenizer)


def build_chat_prompt(messages: list[dict]) -> str:
    """Baut den Prompt im exakten Trainingsformat.

    Gemma4-Prozessoren erzeugen in apply_chat_template andere Spezialtokens
    als das Training. Dadurch verliert der Adapter seinen Stil, deshalb wird
    hier exakt das GEMMA_CHAT_TEMPLATE nachgebaut. Die System-Rolle kennt das
    Training nicht und wird ausgelassen.
    """
    parts = ["<bos>"]
    for message in messages:
        role = message.get("role")
        if role == "system":
            continue
        turn = "user" if role == "user" else "model"
        parts.append(f"<start_of_turn>{turn}\n{message.get('content', '')}<end_of_turn>\n")
    parts.append("<start_of_turn>model\n")
    return "".join(parts)


def load_adapter_and_tokenizer(device, use_bf16: bool | None, adapter_path, max_seq_length: int = MAX_SEQ_LENGTH):
    """Laedt einen trainierten LoRA-Adapter direkt ueber Unsloth.

    PeftModel.from_pretrained scheitert an den gepatchten Gemma4-Layern
    ('Gemma4ClippableLinear is not supported'), Unsloth laedt den lokalen
    Adapterordner selbst korrekt.
    """
    from unsloth import FastLanguageModel
    import torch

    bf16_supported = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = _resolve_dtype(use_bf16, bf16_supported)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(adapter_path),
        max_seq_length=max_seq_length,
        dtype=dtype,
        load_in_4bit=True,
    )
    return model, tokenizer


def run_chat(model, tokenizer, device: str):
    """Startet den interaktiven Terminal-Chat."""
    import torch
    from unsloth import FastLanguageModel

    FastLanguageModel.for_inference(model)
    tok = _text_tokenizer(tokenizer)

    print("\n" + "=" * 60)
    print("  WhatsApp Finetune Chat")
    print("  Modell: Gemma 4 E2B + LoRA Adapter")
    print("  Commands:  /exit = Beenden  |  /clear = Chat zurücksetzen")
    print("=" * 60)
    print()

    chat_history = []

    while True:
        try:
            user_input = input("Du > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n/exit")
            break

        if not user_input:
            continue

        if user_input == "/exit":
            break

        if user_input == "/clear":
            chat_history = []
            print("   ↻  Chat zurückgesetzt.\n")
            continue

        prompt_text = build_chat_prompt(chat_history + [{"role": "user", "content": user_input}])
        prompt = tok(prompt_text, return_tensors="pt").input_ids.to(device)

        # Generiere Antwort
        with torch.inference_mode():
            outputs = model.generate(
                prompt,
                max_new_tokens=150,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=(
                    tok.pad_token_id
                    if tok.pad_token_id is not None
                    else tok.eos_token_id
                ),
            )

        # Decodiere nur die neuen Tokens
        response_ids = outputs[0][prompt.shape[1]:]
        response = tok.decode(response_ids, skip_special_tokens=True).strip()

        # Entferne eventuelles nachfolgendes <end_of_turn>
        if "<end_of_turn>" in response:
            response = response.split("<end_of_turn>")[0].strip()
        if response.endswith("<eos>"):
            response = response[:-len("<eos>")].strip()

        print(f"Modell > {response}\n")

        # Aktualisiere History
        chat_history.append({"role": "user", "content": user_input})
        chat_history.append({"role": "assistant", "content": response})

        # Begrenze History auf die letzten 20 Turns (40 Nachrichten)
        if len(chat_history) > 40:
            chat_history = chat_history[-40:]

    print("\n👋  Tschüss!\n")


# ──────────────────────────────────────────────────────────
# SECTION 5B: Status Helper
# ──────────────────────────────────────────────────────────

def _write_status(status_path, data):
    """Schreibt Training-Status in JSON-Datei."""
    try:
        _atomic_write_json(status_path, data)
    except OSError:
        pass


class StatusHeartbeat:
    """Haelt die Statusdatei in der Vorbereitung mit frischem Heartbeat aktuell.

    Modell-Laden und Dataset-Aufbau dauern mehrere Minuten. Ohne diesen Thread
    wirkt die Statusdatei in dieser Zeit eingefroren.
    """

    def __init__(self, status_path):
        self.status_path = status_path
        self._stop = threading.Event()
        self._thread = None
        self._stage = "preparing"
        self._extra = {}

    def start(self):
        if not self.status_path:
            return self
        self._flush()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def set_stage(self, stage, **extra):
        self._stage = stage
        self._extra = dict(extra)
        if self.status_path:
            self._flush()

    def _loop(self):
        while not self._stop.wait(20):
            self._flush()

    def _flush(self):
        payload = {
            "status": self._stage,
            "progress_pct": 0,
            "heartbeat_at": datetime.now(timezone.utc).isoformat(),
        }
        payload.update(self._extra)
        _write_status(self.status_path, payload)

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)


def _update_meta_status(output_dir, status: str) -> None:
    """Haelt meta.json mit dem Live-Status synchron und raeumt die PID-Datei auf."""
    meta_path = Path(output_dir) / "meta.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = None
        if isinstance(meta, dict):
            meta["training_status"] = status
            stats = meta.setdefault("stats", {})
            now = datetime.now(timezone.utc).isoformat()
            if status == "completed":
                stats["training_completed"] = now
            elif status == "failed":
                stats["training_failed"] = now
            try:
                _atomic_write_json(meta_path, meta)
            except OSError:
                pass
    pid_path = Path(output_dir) / "training.pid"
    if pid_path.exists():
        try:
            pid_path.unlink()
        except OSError:
            pass


# ──────────────────────────────────────────────────────────
# SECTION 6: Main Flow
# ──────────────────────────────────────────────────────────

def main():
    ensure_project_venv()
    args = parse_args()

    # Config-based training: override CLI args
    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            config = json.load(f)
        config_paths = config.get("chats", config.get("zips", config.get("zip")))
        if config_paths is not None:
            args.zip_paths = [config_paths] if isinstance(config_paths, str) else list(config_paths)
            args.chat_paths = None
        for key in (
            "name", "output", "epochs", "lr", "lora_r", "lora_alpha", "batch_size",
            "grad_accum", "max_seq_length", "context_turns", "general_ratio", "seed",
            "save_steps", "save_total_limit", "resume", "dataloader_workers", "max_steps",
            "packing", "background", "use_openassistant", "dry_run", "device", "bf16", "no_bf16",
        ):
            if key in config:
                setattr(args, key, config[key])
        if "model_dir" in config:
            args.output = config["model_dir"]

    try:
        validate_training_args(args)
    except ValueError as exc:
        print(f"❌  Ungültige Trainingskonfiguration: {exc}")
        sys.exit(2)

    if args.chat_only:
        check_and_install_deps(args.no_install)
        device = setup_device(args.device)
        adapter_path = Path(args.output) / "adapter"
        if not adapter_path.exists():
            print(f"❌  Kein Adapter gefunden unter {adapter_path}")
            sys.exit(1)
        bf16_arg = True if args.bf16 else (False if args.no_bf16 else None)
        model, tokenizer = load_adapter_and_tokenizer(device, bf16_arg, adapter_path, args.max_seq_length)
        print(f"   📂  Adapter geladen: {adapter_path}")
        run_chat(model, tokenizer, device)
        return

    try:
        chat_paths = resolve_chat_paths(args.zip_paths + (args.chat_paths or []))
    except (FileNotFoundError, ValueError) as exc:
        print(f"❌  {exc}")
        sys.exit(2)

    status_path = os.path.join(args.output, "training_status.json") if args.background else None
    heartbeat = StatusHeartbeat(status_path).start()

    print("\n" + "─" * 60)
    print(f"  WhatsApp Finetune v{VERSION} — Gemma QLoRA")
    print("─" * 60)

    # 1. Extrahiere & Parse Chat(s)
    try:
        parsed_chats = parse_chat_files(chat_paths)
    except (OSError, ValueError, zipfile.BadZipFile, RuntimeError) as exc:
        heartbeat.stop()
        _update_meta_status(args.output, "failed")
        if status_path:
            _write_status(status_path, {"status": "failed", "error": str(exc)})
        sys.exit(f"Import fehlgeschlagen: {exc}")
    message_count = sum(len(chat["messages"]) for chat in parsed_chats)
    for chat in parsed_chats:
        print(f"   📄 {Path(chat['path']).name}: {len(chat['messages']):,} Nachrichten")
    heartbeat.set_stage("parsing_chat", chats=len(parsed_chats), messages=message_count)

    print(f"   ✓ {message_count:,} Nachrichten gesamt")

    clean_messages = [m for chat in parsed_chats for m in chat["clean_messages"]]
    removed = message_count - len(clean_messages)
    if removed:
        print(f"   🗑  {removed} Medien-Nachrichten herausgefiltert")
    if not clean_messages:
        message = "Keine verwertbaren Textnachrichten in den ausgewählten Chats gefunden."
        heartbeat.stop()
        _update_meta_status(args.output, "failed")
        if status_path:
            _write_status(status_path, {"status": "failed", "error": message})
        print(f"❌  {message}")
        return

    # 2. Teilnehmer-Erkennung
    participants = detect_participants(clean_messages)
    if args.name:
        target_name = args.name
        if target_name not in participants:
            similar = [p for p in participants if args.name.lower() in p.lower()]
            if len(similar) == 1:
                target_name = similar[0]
                print(f"   🔍  '{args.name}' nicht exakt gefunden, verwende '{target_name}'")
            else:
                if args.background or args.dry_run:
                    heartbeat.stop()
                    _update_meta_status(args.output, "failed")
                    if status_path:
                        _write_status(status_path, {"status": "failed", "error": "Ziel nicht eindeutig"})
                    sys.exit("Bitte einen eindeutigen Teilnehmernamen angeben.")
                print("Kein eindeutiger Treffer. Bitte Ziel auswählen.")
                target_name = select_participant(participants)
    else:
        target_name = select_participant(participants)

    print(f"\n   🎯  Ziel-Person: {target_name}")

    # 3. Baue Trainings-Paare pro Chat, niemals über Chatgrenzen hinweg
    pairs = []
    pair_stats = []
    for chat in parsed_chats:
        chat_pairs = build_conversation_pairs(
            chat["clean_messages"], target_name, context_turns=args.context_turns
        )
        pairs.extend(chat_pairs)
        pair_stats.append((Path(chat["path"]).name, len(chat_pairs)))
    print_chat_stats(clean_messages, pairs, target_name)
    for filename, count in pair_stats:
        print(f"   {filename}: {count:,} Paare")

    if len(pairs) < 50:
        print("\n   ⚠  WARNUNG: Weniger als 50 Trainings-Paare!")
        print("      Die Qualität des Fine-Tunings wird darunter leiden.")
        if not (args.background or args.dry_run) and input("   Trotzdem fortfahren? (j/n): ").strip().lower() != "j":
            heartbeat.stop()
            return

    general_de = []
    if args.general_ratio > 0:
        if args.use_openassistant:
            cache_path = Path(args.output) / "cache" / "openassistant_de.json"
            general_de = load_openassistant_de(max_samples=500, cache_path=cache_path)
        else:
            general_de = get_german_fallback()

    if args.parse_only or args.dry_run:
        check_and_install_deps(args.no_install, minimal=True)
        heartbeat.set_stage("building_dataset")
        train, val, test = build_dataset(
            pairs, general_de, general_ratio=args.general_ratio, seed=args.seed
        )
        if args.dry_run:
            heartbeat.stop()
            print(f"\n✅  Dry-Run erfolgreich: {len(train):,} Train, {len(val):,} Val, {len(test):,} Test")
            return
        split_data = {"train": train, "val": val, "test": test}
        save_dataset(split_data, args.output)
        heartbeat.stop()
        print("\n✅  Dataset erstellt. Kein Training (--parse-only).")
        return

    # Für Training/Chat: ML-Dependencies + CUDA prüfen
    check_and_install_deps(args.no_install)
    device = setup_device(args.device)
    heartbeat.set_stage("loading_model", progress_pct=5)

    # 4. Baue Dataset
    train, val, test = build_dataset(
        pairs, general_de, general_ratio=args.general_ratio, seed=args.seed
    )
    split_data = {"train": train, "val": val, "test": test}
    save_dataset(split_data, args.output)
    heartbeat.set_stage("loading_model", progress_pct=8, dataset_pairs=len(train) + len(val) + len(test))

    # 6. Lade Modell & Setup LoRA
    bf16_arg = True if args.bf16 else (False if args.no_bf16 else None)
    model, tokenizer = load_model_and_tokenizer(device, bf16_arg, args.max_seq_length)
    model = setup_lora(model, r=args.lora_r, alpha=args.lora_alpha)
    heartbeat.set_stage("loading_model", progress_pct=10, note="LoRA konfiguriert")

    # 7. Training
    trainer = None
    try:
        trainer = train_model(
            model, tokenizer, train, val, args.output, args,
            status_path=status_path, heartbeat=heartbeat,
        )
    except KeyboardInterrupt:
        heartbeat.stop()
        _update_meta_status(args.output, "interrupted")
        if status_path:
            _write_status(status_path, {
                "status": "interrupted",
                "error": "KeyboardInterrupt",
                "checkpoint": find_latest_checkpoint(Path(args.output) / "checkpoints"),
            })
        print("\n\n⚠   Training unterbrochen. Der letzte Checkpoint bleibt erhalten.")
        print("   Fortsetzen mit: --resume auto")
        return
    except Exception as exc:
        heartbeat.stop()
        _update_meta_status(args.output, "failed")
        if status_path:
            _write_status(status_path, {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "heartbeat_at": datetime.now(timezone.utc).isoformat(),
            })
        raise

    # 8. Speichere Adapter
    try:
        save_adapter(trainer, tokenizer, args.output, args.max_seq_length)
    except Exception as exc:
        _update_meta_status(args.output, "failed")
        if status_path:
            _write_status(status_path, {
                "status": "failed",
                "error": f"Adapter-Speichern fehlgeschlagen: {type(exc).__name__}: {exc}",
                "heartbeat_at": datetime.now(timezone.utc).isoformat(),
            })
        raise

    _update_meta_status(args.output, "completed")
    if status_path:
        _write_status(status_path, {"status": "completed", "progress_pct": 100})

    print("\n✅  Training abgeschlossen!")
    print(f"   Adapter: {os.path.join(args.output, 'adapter')}")
    print(f"   Dataset: {os.path.join(args.output, 'dataset')}")

    # 9. Starte Chat (nur im interaktiven Modus)
    if args.background:
        print("   Background-Modus: Beende.")
        return

    print("\n" + "─" * 60)
    try:
        if input("   Terminal-Chat starten? (j/n): ").strip().lower() == "j":
            run_chat(trainer.model, tokenizer, device)
        else:
            print("   Später starten mit:")
            print(f"   python {sys.argv[0]} --output '{args.output}' --chat-only")
    except (EOFError, KeyboardInterrupt):
        print("   Hintergrund: Chat übersprungen.")


if __name__ == "__main__":
    main()
