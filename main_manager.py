#!/usr/bin/env python3
"""
main_manager.py — Modelle verwalten, Trainings starten, mit trainierten Modellen chatten.

Menü-Modi:
    python main_manager.py                  → Interaktives Terminal-Menü
    python main_manager.py --train-background <model_name>  → Training im Hintergrund (systemd)
"""

import argparse
import json
import os
import select
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from version import __version__
from whatsapp_finetune import (
    _atomic_write_json,
    _text_tokenizer,
    build_chat_prompt,
    build_conversation_pairs,
    ensure_project_venv,
    extract_chat_from_zip,
    filter_media,
    find_latest_checkpoint,
    load_adapter_and_tokenizer,
    parse_messages,
)

# ──────────────────────────────────────────────────────────
# SECTION 1: Constants & Paths
# ──────────────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).resolve().parent
CHATS_DIR = SCRIPT_DIR / "chats"
MODELS_DIR = SCRIPT_DIR / "models"
SERVICE_DIR = SCRIPT_DIR / "service"
SERVICE_FILE = SERVICE_DIR / "whatsapp-finetune@.service"
SYSTEMD_SERVICE_NAME = "whatsapp-finetune@"
SYSTEMD_TARGET = "/etc/systemd/system/whatsapp-finetune@.service"

TRAINING_SCRIPT = SCRIPT_DIR / "whatsapp_finetune.py"

TERMINAL_STATUSES = {"completed", "failed", "cancelled", "interrupted"}

# ──────────────────────────────────────────────────────────
# SECTION 2: Terminal UI Helpers
# ──────────────────────────────────────────────────────────

C = {
    "reset": "\033[0m", "bold": "\033[1m", "dim": "\033[2m",
    "red": "\033[31m", "green": "\033[32m", "yellow": "\033[33m",
    "blue": "\033[34m", "magenta": "\033[35m", "cyan": "\033[36m",
    "white": "\033[37m", "bg_green": "\033[42m", "bg_blue": "\033[44m",
    "bg_red": "\033[41m", "bg_yellow": "\033[43m",
}


def cprint(text, color=None, bold=False, end="\n"):
    """Druckt farbigen Text im Terminal."""
    parts = []
    if bold:
        parts.append(C["bold"])
    if color and color in C:
        parts.append(C[color])
    parts.append(text)
    parts.append(C["reset"])
    print("".join(parts), end=end)


def clear_screen():
    if os.name != "nt" and not os.environ.get("TERM"):
        return
    os.system("cls" if os.name == "nt" else "clear")


def header(title):
    """Druckt eine formatierte Kopfzeile."""
    print()
    cprint("─" * 60, color="dim")
    cprint(f"  {title}", color="cyan", bold=True)
    cprint("─" * 60, color="dim")
    print()


def input_number(prompt, min_val, max_val):
    """Liest eine Zahl innerhalb eines Bereichs."""
    while True:
        try:
            val = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        try:
            if not val:
                return None
            num = int(val)
            if min_val <= num <= max_val:
                return num
        except ValueError:
            pass
        cprint(f"  Bitte eine Zahl zwischen {min_val} und {max_val} eingeben.", color="red")


def select_from_list(title, items, multi=False):
    """Zeigt eine Liste und lässt den User ein Item auswählen."""
    if not items:
        return [] if multi else None
    print()
    cprint(f"  {title}", color="yellow", bold=True)
    for i, item in enumerate(items):
        label = item if isinstance(item, str) else item.get("label", str(item))
        num = i + 1
        if isinstance(item, dict) and item.get("dim"):
            cprint(f"    [{num}] {label}", color="dim")
        else:
            print(f"    [{C['cyan']}{num}{C['reset']}] {label}")
    print()

    if multi:
        cprint("  Mehrfachauswahl: Nummern durch Komma trennen (z.B. 1,3,5)", color="dim")
        cprint("  Oder 'a' für alle, Enter für Abbruch", color="dim")
        while True:
            try:
                raw = input("  > ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print()
                return []
            if not raw:
                return []
            if raw == "a":
                return list(range(len(items)))
            try:
                indices = []
                for token in raw.split(","):
                    token = token.strip()
                    if "-" in token:
                        start, end = [int(part.strip()) for part in token.split("-", 1)]
                        if start > end:
                            start, end = end, start
                        indices.extend(range(start - 1, end))
                    else:
                        indices.append(int(token) - 1)
                indices = list(dict.fromkeys(indices))
                if indices and all(0 <= i < len(items) for i in indices):
                    return indices
            except ValueError:
                pass
            cprint("  Ungültig. Beispiele: 1,2,3 oder 1,3-6", color="red")
    else:
        return input_number("  > ", 1, len(items))


def confirm(prompt, default=True):
    """Ja/Nein-Bestätigung."""
    suffix = " [J/n]: " if default else " [j/N]: "
    try:
        val = input(prompt + suffix).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return default
    if not val:
        return default
    return val in ("j", "ja", "y", "yes")


# ──────────────────────────────────────────────────────────
# SECTION 3: Model Management
# ──────────────────────────────────────────────────────────

def list_models():
    """Listet alle gespeicherten Modelle auf."""
    if not MODELS_DIR.exists():
        return []
    models = []
    for d in sorted(MODELS_DIR.iterdir(), reverse=True):
        if not d.is_dir():
            continue
        meta_path = d / "meta.json"
        meta = {}
        if meta_path.exists():
            try:
                with open(meta_path) as f:
                    meta = json.load(f)
            except (json.JSONDecodeError, IOError):
                pass
        adapter_exists = (d / "adapter" / "adapter_config.json").exists()
        status = meta.get("training_status", "unknown")
        live = _read_live_status(d)
        live_status = live.get("status") if isinstance(live, dict) else None
        if live_status in TERMINAL_STATUSES:
            status = live_status
        models.append({
            "dir": d,
            "name": d.name,
            "display_name": meta.get("display_name", d.name),
            "target_person": meta.get("target_person", "?"),
            "created": meta.get("created", ""),
            "status": status,
            "adapter_exists": adapter_exists,
            "chats_used": meta.get("chats_used", []),
            "stats": meta.get("stats", {}),
        })
    models.sort(key=lambda m: m["created"] or "", reverse=True)
    return models


def show_models():
    """Zeigt alle Modelle mit Details."""
    models = list_models()
    if not models:
        cprint("\n  Keine Modelle gefunden.", color="yellow")
        return

    header(f"Gespeicherte Modelle ({len(models)})")
    for i, m in enumerate(models):
        status_color = "green" if m["status"] == "completed" else ("yellow" if m["status"] == "training" else "red")
        status_icon = "✓" if m["status"] == "completed" else ("⚙" if m["status"] == "training" else "✗")
        adapter_ok = "✓" if m["adapter_exists"] else "✗"

        print(f"  [{C['cyan']}{i+1}{C['reset']}] {C['bold']}{m['name']}{C['reset']}")
        print(f"      Status:   {C[status_color]}{status_icon} {m['status']}{C['reset']}  |  Adapter: {C['green']}{adapter_ok}{C['reset']}")
        print(f"      Person:   {m['target_person']}")
        if m["created"]:
            print(f"      Erstellt: {m['created'][:19]}")
        if m["stats"].get("total_pairs"):
            print(f"      Paare:    {m['stats']['total_pairs']:,}")
            if m["stats"].get("final_loss"):
                print(f"      Loss:     {m['stats']['final_loss']:.4f}")
        print()


def delete_model():
    """Löscht ein Modell nach Bestätigung."""
    models = list_models()
    if not models:
        cprint("\n  Keine Modelle zum Löschen.", color="yellow")
        return

    show_models()
    idx = select_from_list("Modell zum Löschen auswählen (Enter = abbrechen)", [m["name"] for m in models])
    if idx is None:
        return

    model = models[idx - 1]
    if confirm(f"  Modell '{model['name']}' wirklich LÖSCHEN?", default=False):
        shutil.rmtree(model["dir"])
        cprint(f"  ✓ '{model['name']}' gelöscht.", color="green")


# ──────────────────────────────────────────────────────────
# SECTION 4: WhatsApp Chat Scanner
# ──────────────────────────────────────────────────────────

def scan_chats():
    """Scannt den chats/ Ordner nach .zip Dateien und analysiert sie."""
    if not CHATS_DIR.exists():
        return []

    chats = []
    for zip_path in sorted(CHATS_DIR.rglob("*.zip"), key=lambda path: str(path).lower()):
        try:
            info = _analyze_chat_zip(zip_path)
            info["path"] = str(zip_path)
            info["filename"] = zip_path.name
            chats.append(info)
        except Exception as e:
            chats.append({
                "filename": zip_path.name,
                "path": str(zip_path),
                "error": str(e),
                "message_count": 0,
                "participants": [],
            })
    return chats


def _analyze_chat_zip(zip_path):
    """Analysiert eine WhatsApp ZIP und extrahiert Teilnehmer + Statistiken."""
    raw, chat_file = extract_chat_from_zip(zip_path, silent=True)
    messages = parse_messages(raw)
    clean = filter_media(messages)
    from collections import Counter
    participants = Counter(m["sender"] for m in clean)

    return {
        "chat_file": chat_file,
        "raw_message_count": len(messages),
        "message_count": len(clean),
        "participants": [{"name": name, "count": count} for name, count in participants.most_common()],
    }


def _parse_chat_for_pairs(zip_path, target_name):
    """Parst einen Chat und extrahiert Trainings-Paare für eine bestimmte Person."""
    try:
        raw, _ = extract_chat_from_zip(zip_path, silent=True)
    except (FileNotFoundError, ValueError, zipfile.BadZipFile):
        return []
    return build_conversation_pairs(
        filter_media(parse_messages(raw)), target_name, context_turns=2
    )


def _prompt_value(label, default, converter):
    """Liest einen Trainingsparameter mit sauberer Validierung."""
    while True:
        raw = input(f"  {label} (Default: {default}): ").strip()
        if not raw:
            return default
        try:
            value = converter(raw)
            if value <= 0:
                raise ValueError
            return value
        except (TypeError, ValueError):
            cprint("  Bitte einen positiven gültigen Wert eingeben.", color="red")


# ──────────────────────────────────────────────────────────
# SECTION 5: Training Wizard
# ──────────────────────────────────────────────────────────

def training_wizard():
    """Interaktiver Assistent zum Starten eines neuen Trainings."""
    clear_screen()
    header("Training starten")

    # 1. Chats auswählen
    chats = scan_chats()
    if not chats:
        cprint("\n  ❌  Keine WhatsApp .zip Dateien in 'chats/' gefunden!", color="red")
        cprint(f"  Bitte .zip Dateien in {CHATS_DIR} ablegen.", color="dim")
        input("\n  Enter zum Fortfahren...")
        return

    valid_chats = [c for c in chats if "error" not in c]
    if not valid_chats:
        cprint("\n  ❌  Keine gültigen Chat-Dateien gefunden.", color="red")
        input("\n  Enter zum Fortfahren...")
        return

    cprint(f"  {len(valid_chats)} Chat(s) in 'chats/' gefunden:", color="yellow", bold=True)
    chat_items = []
    for c in valid_chats:
        parts = [p["name"] for p in c["participants"]]
        parts_str = ", ".join(parts[:4])
        if len(parts) > 4:
            parts_str += f" +{len(parts)-4}"
        chat_items.append({
            "label": f"{c['filename']} — {c['message_count']:,} Nachrichten — {parts_str}",
        })

    indices = select_from_list("Chats für Training auswählen:", chat_items, multi=True)
    if not indices:
        cprint("  Abgebrochen.", color="dim")
        return

    selected_chats = [valid_chats[i] for i in indices]
    print()
    cprint(f"  ✓ {len(selected_chats)} Chat(s) ausgewählt", color="green")

    # 2. Verfügbare Teilnehmer anzeigen (Intersection)
    all_participants = set()
    first_participants = set(p["name"] for p in selected_chats[0]["participants"])

    for c in selected_chats:
        names = set(p["name"] for p in c["participants"])
        all_participants |= names

    intersection = first_participants.copy()
    for c in selected_chats[1:]:
        names = set(p["name"] for p in c["participants"])
        intersection &= names

    print()
    cprint("  Teilnehmer in ausgewählten Chats:", color="yellow", bold=True)
    totals = {
        name: sum(p["count"] for c in selected_chats for p in c["participants"] if p["name"] == name)
        for name in all_participants
    }
    in_all_names = sorted((n for n in all_participants if n in intersection), key=lambda n: -totals[n])
    partial_names = sorted((n for n in all_participants if n not in intersection), key=lambda n: -totals[n])
    ordered_names = in_all_names + partial_names

    participant_items = []
    for name in ordered_names:
        in_all = name in intersection
        chat_count = sum(1 for c in selected_chats if name in set(p["name"] for p in c["participants"]))
        suffix = f" ({chat_count}/{len(selected_chats)} Chats)"
        if in_all:
            participant_items.append({"label": f"{name} {suffix}"})
        else:
            participant_items.append({"label": f"{name} {suffix} ⚠ nicht in allen!", "dim": True})

    name_idx = select_from_list("Ziel-Person auswählen (Trainings-Stil):", participant_items)
    if name_idx is None:
        return

    target_name = ordered_names[name_idx - 1]

    if target_name not in intersection and len(selected_chats) > 1:
        cprint(f"\n  ⚠  '{target_name}' ist nicht in allen ausgewählten Chats!", color="red")
        if not confirm("  Trotzdem fortfahren? Nur Chats mit dieser Person werden verwendet."):
            return
        selected_chats = [c for c in selected_chats if target_name in set(p["name"] for p in c["participants"])]
        if not selected_chats:
            cprint("  Keine Chats mit dieser Person. Abgebrochen.", color="red")
            return

    cprint(f"\n  ✓ Ziel-Person: {C['green']}{target_name}{C['reset']}", color="green")

    # 3. Modell-Name
    print()
    default_name = f"{target_name.split()[0]}_{datetime.now().strftime('%Y-%m-%d_%H.%M')}"
    name_input = input(f"  Modell-Name [{C['dim']}{default_name}{C['reset']}]: ").strip()
    model_name = name_input if name_input else default_name
    model_dir = MODELS_DIR / model_name

    if model_dir.exists():
        existing = next((m for m in list_models() if m["name"] == model_name), None)
        existing_status = _effective_status(existing)[0] if existing else "unknown"
        if existing_status in ACTIVE_STATUSES:
            cprint(f"\n  ❌  Modell '{model_name}' wird gerade trainiert ({existing_status}).", color="red")
            cprint("  Erst den laufenden Lauf unter [3] Training-Status beenden.", color="dim")
            return
        cprint(f"\n  ⚠  Modell '{model_name}' existiert bereits!", color="red")
        if not confirm("  Überschreiben?"):
            return
        shutil.rmtree(model_dir)

    model_dir.mkdir(parents=True, exist_ok=True)
    cprint(f"  ✓ Modell-Ordner: {model_dir}", color="green")

    # 4. Training-Parameter
    print()
    cprint("  Training-Parameter (Enter = Default):", color="yellow", bold=True)

    epochs = _prompt_value("Epochs", 1, int)
    lr = _prompt_value("Learning Rate", 0.0002, float)
    lora_r = _prompt_value("LoRA Rank", 16, int)
    batch_size = _prompt_value("Batch Size", 4, int)
    grad_accum = _prompt_value("Grad Accum", 4, int)

    # 5. Daten aus allen Chats parsen
    print()
    cprint("  📥  Parse Trainingsdaten aus Chats...", color="cyan")
    all_pairs = []
    for c in selected_chats:
        pairs = _parse_chat_for_pairs(c["path"], target_name)
        all_pairs.extend(pairs)
        cprint(f"      {c['filename']}: {len(pairs)} Paare", color="dim")

    cprint(f"  ✓ Gesamt: {len(all_pairs):,} Trainings-Paare", color="green")

    if len(all_pairs) < 10:
        cprint("\n  ❌  Zu wenige Trainings-Paare (<10)!", color="red")
        return

    # 6. Config speichern
    config = {
        "zip": selected_chats[0]["path"],
        "name": target_name,
        "output": str(model_dir),
        "epochs": epochs,
        "lr": lr,
        "lora_r": lora_r,
        "lora_alpha": lora_r * 2,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "max_seq_length": 512,
        "background": True,
        "resume": "auto",
        "save_steps": 250,
        "save_total_limit": 2,
        "general_ratio": 0.08,
        "use_openassistant": True,
        "model_dir": str(model_dir),
        "chats": [c["path"] for c in selected_chats],
    }

    config_path = model_dir / "training_config.json"
    _atomic_write_json(config_path, config)

    # Meta-Daten
    meta = {
        "model_name": model_name,
        "display_name": f"{target_name} — {datetime.now().strftime('%d.%m.%Y %H:%M')}",
        "target_person": target_name,
        "created": datetime.now().isoformat(),
        "training_status": "preparing",
        "chats_used": [c["filename"] for c in selected_chats],
        "participants_found": sorted(all_participants),
        "training_config": {
            "epochs": config["epochs"],
            "lr": config["lr"],
            "lora_r": config["lora_r"],
            "lora_alpha": config["lora_alpha"],
            "batch_size": config["batch_size"],
            "grad_accum": config["grad_accum"],
            "max_seq_length": config["max_seq_length"],
        },
        "stats": {"total_pairs": len(all_pairs)},
    }
    meta_path = model_dir / "meta.json"
    _atomic_write_json(meta_path, meta)

    # 7. Zusammenfassung
    print()
    cprint("─" * 50, color="dim")
    cprint("  ZUSAMMENFASSUNG", color="cyan", bold=True)
    print(f"  Modell:      {model_name}")
    print(f"  Ziel-Person: {target_name}")
    print(f"  Chats:       {len(selected_chats)} ({', '.join(c['filename'] for c in selected_chats)})")
    print(f"  Paare:       {len(all_pairs):,}")
    print(f"  Epochs:      {config['epochs']}")
    print(f"  LR:          {config['lr']}")
    print(f"  LoRA r:      {config['lora_r']}")
    print(f"  Batch:       {config['batch_size']} × {config['grad_accum']}")
    cprint("─" * 50, color="dim")

    other_active = [
        m["name"] for m in list_models()
        if m["name"] != model_name and _effective_status(m)[0] in ACTIVE_STATUSES
    ]
    if other_active:
        cprint(f"\n  ⚠  Es läuft bereits ein Training: {', '.join(other_active)}", color="yellow")
        cprint("  Parallele Läufe teilen sich die GPU und können sich gegenseitig", color="yellow")
        cprint("  aus dem Speicher werfen.", color="yellow")
        if not confirm("  Trotzdem starten?"):
            return

    if not confirm("\n  Training jetzt starten?"):
        meta["training_status"] = "cancelled"
        _atomic_write_json(meta_path, meta)
        cprint("  Abgebrochen. Training kann später gestartet werden mit:", color="dim")
        cprint(f"    python {sys.argv[0]} --train-background {model_name}", color="dim")
        return

    # 8. Systemd-Service installieren und starten
    _install_systemd_service(model_name, config_path)


# ──────────────────────────────────────────────────────────
# SECTION 6: Chat Interface
# ──────────────────────────────────────────────────────────

def chat_with_model():
    """Startet einen Chat mit einem ausgewählten trainierten Modell."""
    models = list_models()
    trained = [m for m in models if m["adapter_exists"]]
    if not trained:
        cprint("\n  Keine trainierten Modelle mit Adapter gefunden.", color="yellow")
        cprint("  Starte zuerst ein Training.", color="dim")
        input("\n  Enter zum Fortfahren...")
        return

    header("Chat starten")
    chat_items = [
        f"{m['name']} ({m['target_person']}) — {m['stats'].get('total_pairs', '?')} Paare"
        for m in trained
    ]

    idx = select_from_list("Modell auswählen:", chat_items)
    if idx is None:
        return

    model = trained[idx - 1]
    adapter_path = model["dir"] / "adapter"

    print()
    cprint(f"  Lade Modell: {model['name']} ...", color="cyan")

    adapter_config = {}
    config_path = adapter_path / "finetune_config.json"
    if config_path.exists():
        try:
            with open(config_path, encoding="utf-8") as handle:
                adapter_config = json.load(handle)
        except (OSError, json.JSONDecodeError):
            pass

    try:
        model_inst, tokenizer = load_adapter_and_tokenizer(
            "cuda:0",
            None,
            adapter_path,
            int(adapter_config.get("max_seq_length", 512)),
        )
    except ImportError:
        _check_ml_deps()
        model_inst, tokenizer = load_adapter_and_tokenizer(
            "cuda:0",
            None,
            adapter_path,
            int(adapter_config.get("max_seq_length", 512)),
        )

    from unsloth import FastLanguageModel
    FastLanguageModel.for_inference(model_inst)
    tok = _text_tokenizer(tokenizer)

    import torch

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    cprint(f"  ✓ Modell geladen: {model['target_person']}\n", color="green")

    print("=" * 60)
    cprint(f"  Chat mit: {model['display_name']}", color="cyan", bold=True)
    print("  /exit = Beenden  |  /clear = Neustart")
    print("=" * 60)
    print()

    chat_history = []

    while True:
        try:
            user_input = input(f"{C['green']}Du > {C['reset']}").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n/exit")
            break

        if not user_input:
            continue
        if user_input == "/exit":
            break
        if user_input == "/clear":
            chat_history = []
            cprint("  ↻  Chat zurückgesetzt.\n", color="dim")
            continue

        prompt_text = build_chat_prompt(chat_history + [{"role": "user", "content": user_input}])
        prompt = tok(prompt_text, return_tensors="pt").input_ids.to(device)

        with torch.inference_mode():
            outputs = model_inst.generate(
                prompt, max_new_tokens=150, temperature=0.7, top_p=0.9,
                do_sample=True,
                pad_token_id=(
                    tok.pad_token_id
                    if tok.pad_token_id is not None
                    else tok.eos_token_id
                ),
            )

        response_ids = outputs[0][prompt.shape[1]:]
        response = tok.decode(response_ids, skip_special_tokens=True).strip()
        if "<end_of_turn>" in response:
            response = response.split("<end_of_turn>")[0].strip()

        cprint(f"{model['target_person']} > ", color="cyan", end="")
        print(f"{response}\n")

        chat_history.append({"role": "user", "content": user_input})
        chat_history.append({"role": "assistant", "content": response})
        if len(chat_history) > 40:
            chat_history = chat_history[-40:]

    print()
    cprint("  👋  Tschüss!\n", color="dim")


# ──────────────────────────────────────────────────────────
# SECTION 7: Systemd Integration
# ──────────────────────────────────────────────────────────

def _install_systemd_service(model_name, config_path):
    """Installiert und startet den systemd-Service für ein Training."""
    service_name = f"{SYSTEMD_SERVICE_NAME}{model_name}"
    user = os.environ.get("USER", os.environ.get("LOGNAME", "root"))

    print()
    cprint("  🔧  Installiere systemd-Service...", color="cyan")

    # Generiere Service-Datei mit den korrekten Pfaden
    service_content = f"""[Unit]
Description=WhatsApp Finetune - {model_name}
After=network.target
Wants=network-online.target
StartLimitIntervalSec=3600
StartLimitBurst=3

[Service]
Type=simple
User={user}
WorkingDirectory={SCRIPT_DIR}
ExecStart={sys.executable} {SCRIPT_DIR}/main_manager.py --train-background {model_name}
Restart=on-failure
RestartSec=15
TimeoutStartSec=infinity
TimeoutStopSec=120
KillSignal=SIGINT
Environment=PYTHONUNBUFFERED=1
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
"""

    try:
        # Service-Datei schreiben
        subprocess.run(
            ["sudo", "tee", SYSTEMD_TARGET],
            input=service_content.encode(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        subprocess.run(["sudo", "systemctl", "daemon-reload"], check=True)

        # Service starten
        subprocess.run(
            ["sudo", "systemctl", "start", service_name],
            check=True,
            stdout=subprocess.DEVNULL,
        )

        cprint(f"  ✓ Service gestartet: {service_name}", color="green")
        print()
        print("  Status prüfen:")
        print(f"    sudo systemctl status {service_name}")
        print("  Logs anzeigen:")
        print(f"    sudo journalctl -u {service_name} -f")
        print("  Progress:")
        print(f"    python {sys.argv[0]} --status")
        print()

    except subprocess.CalledProcessError:
        cprint("  ⚠  systemd-Installation benötigt sudo.", color="yellow")
        cprint("  Führe manuell aus:", color="dim")
        print(f"    sudo cp {SERVICE_FILE} {SYSTEMD_TARGET}")
        print("    sudo systemctl daemon-reload")
        print(f"    sudo systemctl start {service_name}")
        print()
        # Fallback: direktes Training
        _fallback_training(model_name, config_path)


def _fallback_training(model_name, config_path):
    """Fallback: Training entkoppelt im Hintergrund starten, TUI bleibt bedienbar."""
    model_dir = MODELS_DIR / model_name
    log_path = model_dir / "training.log"
    cprint("\n  Starte Training im Hintergrund (ohne systemd)...", color="yellow")
    try:
        meta_path = model_dir / "meta.json"
        if meta_path.exists():
            try:
                with open(meta_path, encoding="utf-8") as handle:
                    meta = json.load(handle)
            except (OSError, json.JSONDecodeError):
                meta = {"model_name": model_name}
            meta["training_status"] = "training"
            meta.setdefault("stats", {})
            _atomic_write_json(meta_path, meta)
        _write_status_file(model_dir, {"status": "preparing", "progress_pct": 0})
        log_file = open(log_path, "a", encoding="utf-8")
        log_file.write(f"\n=== Training {model_name} gestartet: {datetime.now().isoformat()} ===\n")
        log_file.flush()
        proc = subprocess.Popen(
            [sys.executable, str(TRAINING_SCRIPT), "--config", str(config_path), "--background", "--no-install"],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        cprint(f"  ✓ Training läuft als Prozess {proc.pid}, Logs: {log_path}", color="green")
        cprint("  Status prüfen mit Menüpunkt 3 oder: python main_manager.py --status", color="dim")
        try:
            (model_dir / "training.pid").write_text(str(proc.pid), encoding="utf-8")
        except OSError:
            pass
    except OSError as e:
        cprint(f"\n  ❌  Training konnte nicht gestartet werden: {e}", color="red")
        _write_status_file(model_dir, {"status": "failed", "error": str(e)})


# Status, die ein noch arbeitendes Training bedeuten (Meta- oder Live-Datei).
ACTIVE_STATUSES = {
    "preparing",
    "training",
    "checkpointing",
    "finishing",
    "loading_model",
    "building_dataset",
    "parsing_chat",
}


def _read_live_status(model_dir):
    """Liest training_status.json, gibt {} zurück wenn fehlt oder kaputt."""
    status_path = Path(model_dir) / "training_status.json"
    if not status_path.exists():
        return {}
    try:
        with open(status_path) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, IOError, OSError):
        return {}


def _effective_status(model):
    """Effektiver Status: Live-Datei schlägt meta.json, sonst Meta-Wert."""
    live = _read_live_status(model["dir"])
    status = live.get("status", model["status"])
    return status, live


def _heartbeat_age(live):
    """Sekunden seit dem letzten Heartbeat, None wenn unbekannt."""
    raw = live.get("heartbeat_at")
    if not raw:
        return None
    try:
        ts = datetime.fromisoformat(str(raw))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return max(0, int((datetime.now(timezone.utc) - ts).total_seconds()))
    except (ValueError, TypeError):
        return None


def _service_state(model_name):
    """Systemd Zustand plus Restart Zaehler, ohne Crash bei fehlendem systemctl."""
    service_name = f"{SYSTEMD_SERVICE_NAME}{model_name}"
    state, restarts = "unbekannt", None
    try:
        result = subprocess.run(
            ["systemctl", "is-active", service_name],
            capture_output=True, text=True, timeout=5,
        )
        state = result.stdout.strip() or "unbekannt"
    except Exception:
        pass
    try:
        result = subprocess.run(
            ["systemctl", "show", service_name, "-p", "NRestarts"],
            capture_output=True, text=True, timeout=5,
        )
        for line in result.stdout.splitlines():
            if line.startswith("NRestarts="):
                restarts = int(line.split("=", 1)[1])
    except Exception:
        pass
    return service_name, state, restarts


def _is_training_process(pid):
    """Prueft, ob eine PID zu einem laufenden Training dieses Projekts gehoert."""
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", errors="replace")
    except OSError:
        return False
    return "whatsapp_finetune.py" in cmdline or "main_manager.py" in cmdline


def _stop_training(model):
    """Stoppt Service oder Fallback Prozess und markiert das Training als abgebrochen."""
    service_name = f"{SYSTEMD_SERVICE_NAME}{model['name']}"
    messages = []
    stopped = False
    for cmd in (["sudo", "systemctl", "stop", service_name], ["systemctl", "stop", service_name]):
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if result.returncode == 0:
                stopped = True
                messages.append(f"Service {service_name} gestoppt.")
                break
        except Exception:
            continue
    if not stopped:
        _, state, _ = _service_state(model["name"])
        if state in ("active", "activating"):
            messages.append(f"Service laeuft noch ({state}), stoppen schlug fehl. Manuell: sudo systemctl stop {service_name}")
        else:
            messages.append("Kein aktiver Service gefunden.")

    pid_path = Path(model["dir"]) / "training.pid"
    if pid_path.exists():
        try:
            pid = int(pid_path.read_text().strip())
            if _is_training_process(pid):
                try:
                    os.killpg(os.getpgid(pid), signal.SIGINT)
                except (ProcessLookupError, PermissionError, OSError):
                    os.kill(pid, signal.SIGINT)
                messages.append(f"Prozess {pid} gestoppt.")
            else:
                messages.append("PID-Datei ist veraltet, kein Training mehr aktiv.")
        except (ValueError, OSError) as e:
            messages.append(f"Prozess-Stopp schlug fehl: {e}")
        try:
            pid_path.unlink()
        except OSError:
            pass

    try:
        meta_path = Path(model["dir"]) / "meta.json"
        if meta_path.exists():
            with open(meta_path, encoding="utf-8") as handle:
                meta = json.load(handle)
            meta["training_status"] = "cancelled"
            meta.setdefault("stats", {})["training_cancelled"] = datetime.now().isoformat()
            _atomic_write_json(meta_path, meta)
        _write_status_file(model["dir"], {"status": "cancelled", "error": "Vom Nutzer gestoppt."})
    except (OSError, json.JSONDecodeError):
        pass
    return " ".join(messages)


def _render_training(m, live, debug=False):
    """Eine Modellkarte: kompakt normal, ausfuehrlich im Debug Modus."""
    status = live.get("status", m["status"])
    try:
        progress = float(live.get("progress_pct", 0) or 0)
    except (TypeError, ValueError):
        progress = 0
    current_step = live.get("current_step", 0)
    total_steps = live.get("total_steps", 0)
    current_loss = live.get("current_loss")
    eta = live.get("eta_seconds", 0)
    error = live.get("error", "")

    if status == "completed":
        status_color, status_icon = "green", "✓"
    elif status in ACTIVE_STATUSES:
        status_color, status_icon = "yellow", "⚙"
    else:
        status_color, status_icon = "red", "✗"

    bar_width = 30
    filled = max(0, min(bar_width, int(bar_width * progress / 100)))
    bar = f"{C['bg_green']}{' ' * filled}{C['reset']}{C['dim']}{' ' * (bar_width - filled)}{C['reset']}"

    print(f"  {C['bold']}{m['name']}{C['reset']}")
    print(f"  {bar} {C[status_color]}{progress:.0f}%{C['reset']}")
    print(f"  {C[status_color]}{status_icon} {status}{C['reset']}", end="")
    if current_step and total_steps:
        print(f"  |  Step {current_step}/{total_steps}", end="")
    if current_loss is not None:
        try:
            print(f"  |  Loss: {float(current_loss):.4f}", end="")
        except (TypeError, ValueError):
            pass
    if eta and status in ACTIVE_STATUSES:
        try:
            print(f"  |  ETA: {int(eta) // 60}m {int(eta) % 60}s", end="")
        except (TypeError, ValueError):
            pass
    print()

    person = m.get("target_person", "?")
    pairs = m.get("stats", {}).get("total_pairs")
    age = _heartbeat_age(live)
    _, svc_state, restarts = _service_state(m["name"])
    svc_color = "green" if svc_state == "active" else "dim"
    info = f"  Person: {person}"
    if pairs:
        info += f"  |  Paare: {pairs:,}"
    if age is not None:
        info += f"  |  Heartbeat vor {age}s"
    print(f"  {C['dim']}{info}{C['reset']}")
    rest_txt = f", Restarts: {restarts}" if restarts else ""
    print(f"  Service: {C[svc_color]}{svc_state}{C['reset']}{C['dim']}{rest_txt}{C['reset']}")
    if error and not debug:
        print(f"  {C['red']}Fehler: {str(error)[:160]}{C['reset']}")

    if debug:
        cfg = m.get("training_config", {}) if isinstance(m.get("training_config"), dict) else {}
        if cfg:
            print(f"  {C['dim']}Config: epochs={cfg.get('epochs')} lr={cfg.get('lr')} lora_r={cfg.get('lora_r')} "
                  f"batch={cfg.get('batch_size')}x{cfg.get('grad_accum')} max_seq={cfg.get('max_seq_length')}{C['reset']}")
        chats = m.get("chats_used", [])
        if chats:
            shown = ", ".join(chats[:4])
            more = f" +{len(chats) - 4}" if len(chats) > 4 else ""
            print(f"  {C['dim']}Chats ({len(chats)}): {shown}{more}{C['reset']}")
        checkpoint = find_latest_checkpoint(Path(m["dir"]) / "checkpoints")
        print(f"  {C['dim']}Checkpoint: {checkpoint or 'keiner'}{C['reset']}")
        hb = live.get("heartbeat_at", "unbekannt")
        print(f"  {C['dim']}Heartbeat: {hb} | Pfad: {m['dir']}{C['reset']}")
        if error:
            print(f"  {C['red']}Fehler voll: {error}{C['reset']}")
        log_path = Path(m["dir"]) / "training.log"
        if log_path.exists():
            try:
                lines = [line.rstrip() for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()][-4:]
                for line in lines:
                    print(f"  {C['dim']}LOG: {line[:120]}{C['reset']}")
            except OSError:
                pass
        else:
            print(f"  {C['dim']}Logs: sudo journalctl -u {SYSTEMD_SERVICE_NAME}{m['name']} -f{C['reset']}")
    print("  " + "─" * 50)


def _read_screen_key(timeout):
    """Liest eine Tasteneingabe mit Timeout, None bei keiner Eingabe."""
    if not sys.stdin.isatty():
        time.sleep(timeout)
        return None
    try:
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
    except (OSError, ValueError):
        time.sleep(timeout)
        return None
    if not ready:
        return None
    try:
        line = sys.stdin.readline()
    except (EOFError, KeyboardInterrupt):
        raise KeyboardInterrupt()
    if line == "":
        return None
    return line.strip()


def show_training_status(watch=True):
    """Zeigt den Status aller laufenden Trainings.

    watch=False gibt nur einen Schnappschuss aus und kehrt sofort zurueck,
    damit --status auch in Skripten und Pipes funktioniert.
    """
    header("Training Status")

    models = list_models()
    enriched = []
    for m in models:
        status, live = _effective_status(m)
        enriched.append((m, status, live))

    training_models = [(m, live) for (m, status, live) in enriched if status in ACTIVE_STATUSES]

    # Auch abgeschlossene der letzten 5 Minuten anzeigen (falls gerade fertig)
    for (m, status, live) in enriched:
        if status != "completed":
            continue
        try:
            is_recent = m["created"] and (datetime.now() - datetime.fromisoformat(m["created"])).total_seconds() < 300
        except (ValueError, TypeError):
            is_recent = False
        if is_recent and all(m is not tm for (tm, _) in training_models):
            training_models.append((m, live))

    if not training_models:
        if models:
            cprint("  Keine laufenden Trainings.", color="yellow")
            print()
            for (m, status, live) in enriched:
                error = live.get("error", "")
                line = f"  {m['name']}: {status}"
                if error:
                    line += f" (Fehler: {str(error)[:100]})"
                cprint(line, color="dim")
            print()
            cprint("  Neues Training über Menüpunkt 2 starten.", color="dim")
        else:
            cprint("  Keine Modelle vorhanden.", color="yellow")
        return

    if not watch:
        for (m, status_data) in training_models:
            _render_training(m, status_data, debug=False)
        return

    try:
        debug = False
        while True:
            clear_screen()
            mode = "Debug" if debug else "Auto-Refresh 5s"
            header(f"Training Status ({mode})")
            print(f"  {C['dim']}[1] Zurück  |  [2] {'Kompakt' if debug else 'Weitere Infos'}  |  [3] Trainingslauf beenden{C['reset']}")
            print()

            for (m, status_data) in training_models:
                _, live_now = _effective_status(m)
                if live_now:
                    status_data = live_now
                _render_training(m, status_data, debug=debug)

            try:
                key = _read_screen_key(5)
            except KeyboardInterrupt:
                print()
                return
            if key is None:
                # Keine Taste: Live Liste neu aufbauen und refreshen.
                refreshed = []
                for m in list_models():
                    status, live = _effective_status(m)
                    if status in ACTIVE_STATUSES or (
                        status == "completed" and any(m["name"] == tm["name"] for (tm, _) in training_models)
                    ):
                        refreshed.append((m, live))
                if refreshed:
                    training_models = refreshed
                    continue
                print()
                cprint("  Kein aktives Training mehr.", color="green")
                return
            if key == "1":
                return
            if key == "2":
                debug = not debug
                continue
            if key == "3":
                options = [m for (m, _) in training_models]
                if len(options) == 1:
                    target = options[0]
                else:
                    names = [f"{m['name']} ({_effective_status(m)[0]})" for m in options]
                    try:
                        idx = select_from_list("Welcher Lauf soll beendet werden?", names)
                    except (EOFError, KeyboardInterrupt):
                        print()
                        continue
                    if idx is None:
                        continue
                    target = options[idx - 1]
                if confirm(f"\n  '{target['name']}' wirklich beenden?", default=False):
                    print(f"  {_stop_training(target)}")
                    time.sleep(2)
                    remaining = []
                    for m in list_models():
                        status, live = _effective_status(m)
                        if status in ACTIVE_STATUSES:
                            remaining.append((m, live))
                    training_models = remaining
                    if not training_models:
                        print()
                        cprint("  Kein aktives Training mehr.", color="green")
                        return
                continue

    except KeyboardInterrupt:
        print()
        return


# ──────────────────────────────────────────────────────────
# SECTION 8: Background Training Mode
# ──────────────────────────────────────────────────────────

def train_background(model_name):
    """Startet ein Training im Hintergrund (aufgerufen von systemd)."""
    model_dir = MODELS_DIR / model_name

    meta_path = model_dir / "meta.json"

    def update_meta(**changes):
        if not meta_path.exists():
            return
        try:
            with open(meta_path, encoding="utf-8") as handle:
                meta = json.load(handle)
        except (OSError, json.JSONDecodeError):
            meta = {"model_name": model_name}
        meta.update(changes)
        meta.setdefault("stats", {})
        _atomic_write_json(meta_path, meta)

    if meta_path.exists():
        update_meta(training_status="training")

    config_path = model_dir / "training_config.json"
    if not config_path.exists():
        print(f"❌  Config nicht gefunden: {config_path}")
        _write_status_file(model_dir, {"status": "failed", "error": "Config missing"})
        sys.exit(1)

    print(f"Background Training: {model_name}")
    print(f"Config: {config_path}")

    try:
        subprocess.run(
            [sys.executable, str(TRAINING_SCRIPT), "--config", str(config_path), "--background", "--no-install"],
            check=True,
        )

        # Erfolg
        if meta_path.exists():
            with open(meta_path, encoding="utf-8") as handle:
                meta = json.load(handle)
            meta["training_status"] = "completed"
            meta.setdefault("stats", {})["training_completed"] = datetime.now().isoformat()
            _atomic_write_json(meta_path, meta)

        _write_status_file(model_dir, {"status": "completed", "progress_pct": 100})
        print(f"\n✅  Training abgeschlossen: {model_name}")

    except subprocess.CalledProcessError as e:
        print(f"\n❌  Training fehlgeschlagen: {e}")
        if meta_path.exists():
            update_meta(training_status="failed")
        _write_status_file(model_dir, {"status": "failed", "error": str(e)})
        sys.exit(1)


def _write_status_file(model_dir, data):
    """Schreibt die training_status.json."""
    if isinstance(model_dir, Path):
        status_path = model_dir / "training_status.json"
    else:
        status_path = Path(model_dir) / "training_status.json"
    try:
        _atomic_write_json(status_path, data)
    except OSError:
        pass


# ──────────────────────────────────────────────────────────
# SECTION 9: Main Menu
# ──────────────────────────────────────────────────────────

def _check_ml_deps():
    """Prüft ob ML-Pakete installiert sind und bietet Installation an."""
    missing = []
    broken = []
    for pkg in ["unsloth", "torch", "transformers", "peft"]:
        try:
            __import__(pkg.replace("-", "_"))
        except ImportError:
            missing.append(pkg)
        except Exception as exc:
            broken.append(f"{pkg} ({type(exc).__name__}: {exc})")
    if broken:
        cprint("\n  Diese Pakete sind installiert, aber defekt:", color="red")
        for entry in broken:
            cprint(f"    - {entry}", color="red")
        cprint("  Nutze die Projekt-Umgebung: venv/bin/python main_manager.py", color="yellow")
        cprint("  Oder installiere die Pakete in einer frischen Umgebung neu.", color="dim")
        return
    if missing:
        cprint(f"\n  📦  Fehlende Pakete: {', '.join(missing)}", color="yellow")
        if confirm("  Jetzt installieren?"):
            import subprocess as sp
            sp.check_call([sys.executable, "-m", "pip", "install", "--quiet", "--break-system-packages", *missing])
            cprint("  ✓ Installation abgeschlossen\n", color="green")


def _has_active_training():
    """True wenn mindestens ein Modell einen aktiven Status hat."""
    for m in list_models():
        status, _ = _effective_status(m)
        if status in ACTIVE_STATUSES:
            return True
    return False


def show_help():
    """Zeigt die wichtigsten Erklaerungen fuer neue Nutzer."""
    clear_screen()
    header("Hilfe & Anleitung")

    cprint("  Was macht dieses Programm?", color="yellow", bold=True)
    print("  Es liest WhatsApp-Chat-Exporte (.zip), baut daraus Trainingspaare und")
    print("  trainiert ein Sprachmodell, das den Schreibstil einer Person nachahmt.")
    print("  Alles laeuft lokal, die Chats verlassen den Rechner nicht.")

    print()
    cprint("  Schnellstart", color="yellow", bold=True)
    print("  1. Chat exportieren: WhatsApp > Chat > Exportieren > Ohne Medien")
    print("  2. Die .zip-Datei nach chats/ kopieren (Unterordner sind erlaubt)")
    print("  3. Hier [2] Training starten waehlen")
    print("  4. Chats auswaehlen: a = alle, oder Nummern wie 1,3,5")
    print("  5. Ziel-Person waehlen: ihr Stil wird trainiert")
    print("  6. Namen und Parameter bestaetigen, mit j starten")

    print()
    cprint("  Was passiert beim Training?", color="yellow", bold=True)
    print("  Der Chat wird geparst und in Frage/Antwort-Paare zerlegt. Gemma 4 E2B")
    print("  wird mit QLoRA trainiert, es entsteht nur ein kleiner Adapter. Der")
    print("  Fortschritt steht live unter [3]. Checkpoints erlauben das Fortsetzen")
    print("  nach einem Abbruch. Je nach Datenmenge dauert ein Lauf 20 bis 60 Minuten.")

    print()
    cprint("  Menuepunkte", color="yellow", bold=True)
    print("  [1] Chat mit einem fertig trainierten Modell starten")
    print("  [2] Neues Training starten (Assistent)")
    print("  [3] Training-Status mit Fortschritt, Loss und Logs")
    print("  [4] Modelle ansehen und loeschen")
    print("  [5] Beenden (laufendes Training laeuft im Hintergrund weiter)")
    print("  [6] SoftClose: nur die Oberflaeche schliessen, Training laeuft weiter")
    print("  [7] Diese Hilfe")

    print()
    cprint("  Wo liegen die Dateien?", color="yellow", bold=True)
    print("  chats/                            Deine WhatsApp-Zips")
    print("  models/<name>/adapter/            Fertiges Modell (LoRA-Adapter)")
    print("  models/<name>/dataset/            Trainings-, Val- und Testdaten")
    print("  models/<name>/training_status.json  Live-Status")
    print("  models/<name>/training.log        Log des Hintergrundlaufs")

    print()
    cprint("  Befehle ausserhalb des Menues", color="yellow", bold=True)
    print("  python main_manager.py --status       Status einmal anzeigen")
    print("  python main_manager.py --watch        Status live verfolgen")
    print("  python main_manager.py --list-chats   Chats auflisten")
    print("  python whatsapp_finetune.py --chats chats/ --name \"Name\" --dry-run")
    print("  python whatsapp_finetune.py --output models/<name> --chat-only")
    print()
    print("  Alle Befehle nutzen automatisch die Projekt-Umgebung (venv/).")

    print()
    cprint("  Wenn etwas schiefgeht", color="yellow", bold=True)
    print("  - Im Status [3] zeigt Taste [2] Details und die letzten Log-Zeilen.")
    print("  - Laufenden Lauf beenden: Status [3], dann Taste [3].")
    print("  - Zu wenige Paare: mehr oder groessere Chats waehlen (mind. 200 Paare).")
    print("  - Schlechte Qualitaet: 1 Epoch lassen, Lernrate und Rank nicht erhoehen.")
    print()
    input("  Enter zum Zurueckgehen...")


def main_menu():
    """Hauptmenü-Schleife."""
    while True:
        clear_screen()
        cprint("\n  ╔══════════════════════════════════════════╗", color="cyan")
        cprint("  ║        WhatsApp Finetune Manager          ║", color="cyan", bold=True)
        cprint("  ╚══════════════════════════════════════════╝", color="cyan")

        # Status-Zeile
        model_count = len(list_models())
        chat_count = len(list(CHATS_DIR.rglob("*.zip"))) if CHATS_DIR.exists() else 0
        print(f"\n  Modelle: {C['green']}{model_count}{C['reset']}  |  Chats: {C['yellow']}{chat_count}{C['reset']}")
        print()

        menu_items = [
            "Chat starten (mit trainiertem Modell)",
            "Training starten (neuer Chat → neues Modell)",
            "Training-Status anzeigen",
            "Modelle verwalten (löschen)",
            "Beenden",
            "SoftClose (TUI beenden, Modelltraining läuft weiter)",
            "Hilfe (Anleitung und wichtige Befehle)",
        ]
        menu_colors = ["cyan", "yellow", "blue", "magenta", "dim", "green", "white"]

        for i, (item, color) in enumerate(zip(menu_items, menu_colors)):
            print(f"  {C[color]}[{i+1}]{C['reset']} {item}")

        print()
        try:
            choice = input_number("  Auswahl > ", 1, len(menu_items))
        except KeyboardInterrupt:
            print()
            choice = 6

        if choice is None:
            continue

        try:
            if choice == 1:
                _check_ml_deps()
                chat_with_model()
            elif choice == 2:
                training_wizard()
                try:
                    input("\n  Enter zum Fortfahren...")
                except (EOFError, KeyboardInterrupt):
                    print()
            elif choice == 3:
                show_training_status(watch=True)
                try:
                    input("\n  Enter zum Fortfahren...")
                except (EOFError, KeyboardInterrupt):
                    print()
            elif choice == 4:
                delete_model()
                try:
                    input("\n  Enter zum Fortfahren...")
                except (EOFError, KeyboardInterrupt):
                    print()
            elif choice == 5:
                if _has_active_training():
                    if not confirm("\n  Training läuft im Hintergrund weiter. Wirklich beenden?", default=True):
                        continue
                    cprint("  Training läuft im Hintergrund weiter, Status mit Menüpunkt 3 oder --status.", color="dim")
                print()
                cprint("  👋  Tschüss!\n", color="dim")
                break
            elif choice == 6:
                print()
                cprint("  TUI wird beendet, Modelltraining läuft im Hintergrund weiter.", color="green")
                cprint("  Status prüfen mit: python main_manager.py --status", color="dim")
                print()
                break
            elif choice == 7:
                show_help()
        except (EOFError, KeyboardInterrupt):
            print()
            continue


# ──────────────────────────────────────────────────────────
# SECTION 10: Entry Point
# ──────────────────────────────────────────────────────────

def main():
    ensure_project_venv()
    parser = argparse.ArgumentParser(
        description=f"WhatsApp Finetune Manager v{__version__}",
        epilog="Ohne Argumente startet das interaktive Menue (dort [7] Hilfe).",
    )
    parser.add_argument("--train-background", metavar="MODEL_NAME", help="Training für Modell im Hintergrund starten (systemd)")
    parser.add_argument("--status", action="store_true", help="Training-Status einmal anzeigen")
    parser.add_argument("--watch", action="store_true", help="Training-Status live verfolgen (Auto-Refresh)")
    parser.add_argument("--list-chats", action="store_true", help="Chats mit Nachrichtenzahlen und Teilnehmern ausgeben")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args()

    if args.train_background:
        train_background(args.train_background)
    elif args.status:
        show_training_status(watch=False)
    elif args.watch:
        show_training_status(watch=True)
    elif args.list_chats:
        chats = scan_chats()
        for chat in chats:
            if "error" in chat:
                print(f"FEHLER\t{chat['filename']}\t{chat['error']}")
                continue
            participants = ", ".join(p["name"] for p in chat["participants"][:5])
            print(f"{chat['message_count']}\t{chat['filename']}\t{participants}")
    else:
        main_menu()


if __name__ == "__main__":
    main()
