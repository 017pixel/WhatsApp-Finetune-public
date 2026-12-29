# WhatsApp Finetune

WhatsApp-Exporte lokal auswerten, Trainingspaare erstellen und ein Gemma-Modell mit QLoRA anpassen.

## Ohne private Daten ausprobieren

Mit Python ab 3.10 im Projektordner ausführen. Der Benchmark erzeugt 120 künstliche Nachrichten und benötigt keine GPU.

```bash
python3 benchmark.py --smoke --output benchmark.json
```

[Installation](setup.md) · [Datenfluss](how_it_works_in_detail.md) · [Änderungen](CHANGELOG.md)

## Private Daten schützen

Verarbeite nur Chats, für die alle Beteiligten zugestimmt haben. Nutze eine lokale, geschützte Umgebung.
Namen, Nachrichten und Dateinamen können in Terminalausgaben, Trainingsdaten und Logs stehen.
Adapter und Checkpoints können Text aus dem Training wiedergeben. Teile diese Dateien nicht.
Git ignoriert Standardordner und typische Exportformate. Prüfe eigene Ausgabeordner vor jedem Commit.
Modell- und Paketdownloads sowie optional OpenAssistant benötigen Netzwerkzugriff.

Pro ZIP wird eine eindeutige `_chat.txt` bevorzugt. Sonst darf nur eine Textdatei enthalten sein.
Die entpackte Textdatei darf maximal 128 MiB groß sein. Teile größere Exporte an Nachrichtengrenzen auf.
Bei mehreren passenden Personen verlangt die CLI eine eindeutige Auswahl.

## Arbeit mit KI-Agenten

Die Projektskills [chat-import](.agents/skills/chat-import/SKILL.md) und [release-check](.agents/skills/release-check/SKILL.md)
beschreiben Tests mit künstlichen Daten und die Prüfung vor einer Veröffentlichung.

**Multi-Chat Training**: Mehrere ZIP-Dateien, Verzeichnisse oder Globs in einem Lauf.

**Lange Läufe**: Checkpoints, Status-Heartbeats, atomare Statusdateien und automatisches Resume.

**Benchmarks**: Parser- und Dataset-Smoke-Test ohne GPU, optionaler Vergleich mehrerer Transformers-Modelle.

**Systemd Integration**: Headless-Training auf Linux-Servern mit Neustart bei Fehlern.

**Model Manager**: Modelle, Chats und Trainingsstatus im Terminal verwalten.

---

## How It Works

```
 WhatsApp .zip exports
         │
         v
    Chat Parser               <- Extract & clean messages
         │
         v
    Dataset Builder           <- Multi-turn conversation pairs + OpenAssistant DE
         │
         v
    QLoRA Training            <- Unsloth + Gemma 4 E2B, 4-bit, LoRA rank 16
         │
         v
    LoRA Adapter (~120 MB)     <- Saved to models/<name>/adapter/
         │
         v
    Terminal Chat             <- Load adapter, interactive chat with full history
```

### Pipeline Steps

| Step | Description |
|------|-------------|
| **Parse** | Regex extracts timestamps, sender names, and messages from WhatsApp `_chat.txt` |
| **Filter** | Media placeholders (`Audio weggelassen`, `Bild weggelassen`, etc.) are removed |
| **Pair** | Single-turn (direct reply) and multi-turn (2-message conversation context) pairs built |
| **Mix** | 5-10% general German text from OpenAssistant prevents catastrophic forgetting |
| **Train** | Gemma 4 E2B (2.3B effective params) fine-tuned with QLoRA via Unsloth |
| **Chat** | Interactive terminal loop with full session history, temperature-sampled generation |

---

## Projektstruktur

```
WhatsApp_Finetune/
├── main_manager.py              # Terminal manager: train, chat, manage models
├── whatsapp_finetune.py         # Training engine: parse, build dataset, QLoRA train
├── benchmark.py                  # Core-Smoke-Test und optionaler Modellvergleich
├── version.py                    # Zentrale Projektversion
├── requirements.txt             # Python dependencies
├── requirements-dev.txt         # Test-Abhängigkeiten
├── pyproject.toml                # Pytest-Konfiguration
│
├── chats/                       # Drop WhatsApp .zip files here for training
├── models/                      # Trained models stored with metadata
│   └── <model_name>/
│       ├── adapter/             # LoRA weights (~120 MB)
│       ├── meta.json            # Training metadata and statistics
│       └── training_status.json # Live progress during training
│
├── service/                     # systemd service template
├── .github/workflows/ci.yml      # GitHub Actions für Tests und CLI-Smoke-Checks
├── tests/                       # Pytest test suite
│
├── setup.md                     # Installation and setup guide
└── how_it_works_in_detail.md    # Deep dive into architecture and training
```

---

## Quick Start

See [setup.md](setup.md) for detailed installation instructions.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place WhatsApp .zip exports in chats/
cp "WhatsApp Chat - My Chat.zip" chats/

# 3. Start the manager
python main_manager.py

# 4. Use the menu:
#    [1] Chat with a trained model
#    [2] Start new training (wizard: select chats, target person, configure)
#    [3] View training progress
#    [4] Manage models
#    [5] Exit
#    [6] SoftClose (close TUI, background training keeps running)
#    [7] Help (quick start, menu guide, commands, troubleshooting)
```

---

## CLI

### main_manager.py

```bash
python main_manager.py                        # Interactive terminal menu (Help = [7])
python main_manager.py --status               # Training-Status einmalig anzeigen
python main_manager.py --watch                # Training-Status live verfolgen
python main_manager.py --list-chats           # Chats rekursiv scannen
python main_manager.py --train-background <model>  # Background training (systemd)
```

### whatsapp_finetune.py (standalone)

```bash
python whatsapp_finetune.py --zip "chat.zip" --name "Name"   # Einzelner Chat
python whatsapp_finetune.py --zip one.zip --zip two.zip --name "Name"  # Mehrere ZIPs
python whatsapp_finetune.py --chats chats --name "Name" --dry-run  # Verzeichnis prüfen
python whatsapp_finetune.py --chats chats --name "Name" --parse-only # Dataset erstellen
python whatsapp_finetune.py --output models/name --chat-only      # Adapter laden
python whatsapp_finetune.py --config config.json --background     # Config-basiertes Training
python whatsapp_finetune.py --config config.json --resume auto    # letzten Checkpoint nutzen
```

`--chats` akzeptiert mehrere ZIP-Dateien und Verzeichnisse. Verzeichnisse werden rekursiv durchsucht. Paare werden pro ZIP gebaut, dadurch entsteht kein künstlicher Übergang zwischen zwei Chats.

### Benchmarks

Der Core-Benchmark läuft ohne CUDA und ohne die großen ML-Abhängigkeiten:

```bash
python benchmark.py --smoke --output benchmark.json
```

Mehrere kleine Modelle können mit denselben Prompts verglichen werden. Die Modelle werden erst mit `--model` geladen:

```bash
python benchmark.py \
  --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --prompt "Was steht heute an?" \
  --max-new-tokens 64
```

Der Benchmark gibt Ladezeit, mittlere Generierungszeit und Tokens pro Sekunde als JSON aus. Fehler einzelner Modelle stoppen den Vergleich nicht.

### Lange Trainingsläufe

Während des Trainings liegen Checkpoints unter `checkpoints/`. Standardmäßig wird alle 250 Schritte gespeichert und es bleiben zwei Checkpoints erhalten. Bei Abbruch startet `--resume auto` mit dem numerisch letzten gültigen Checkpoint. Der Manager schreibt Status und Heartbeats atomar nach `training_status.json`.

---

## Model

| Property | Value |
|----------|-------|
| Base Model | `unsloth/gemma-4-E2B-it` |
| Parameters | 5.1B total / 2.3B effective |
| License | Apache 2.0 (no token required) |
| Languages | 140+ including German |
| Context | 128K tokens |

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Quantization | 4-bit NF4 + Double Quant |
| LoRA Rank (r) | 16 |
| LoRA Alpha | 32 |
| Target Modules | q,k,v,o,gate,up,down (all-linear) |
| Learning Rate | 2e-4 |
| Scheduler | Cosine + 10% warmup |
| Batch Size | 4 x 4 grad accum = eff. 16 |
| Max Seq Length | 512 tokens |
| Default Epochs | 1 |

### Hardware Requirements

| GPU | VRAM | Status |
|-----|------|--------|
| Tesla T4 | 16 GB | Comfortable (~5-7 GB) |
| RTX 3060 | 12 GB | Comfortable (~5-7 GB) |
| RTX 2060 | 6 GB | Minimum (~5-6 GB) |

---

## Systemd Integration (Linux Server)

The manager can install and start a systemd service that runs training as a background process. The service stops automatically when training completes.

```bash
# In the manager menu, option [2] Training starten
# The wizard creates the service and starts it

# Alternative manual control:
sudo systemctl start whatsapp-finetune@<model_name>
sudo systemctl status whatsapp-finetune@<model_name>
sudo journalctl -u whatsapp-finetune@<model_name> -f
```

---

## Documentation

- [Setup Guide](setup.md) - Installation, dependencies, first run
- [How It Works in Detail](how_it_works_in_detail.md) - Architecture, training pipeline, data flow

---

## Tests

```bash
python -m pytest tests/ -v
```

Die Tests decken Chat-Parsing, Mehrdatei-Auswahl, Dataset-Deduplizierung, Checkpoint-Auswahl, atomare Statusdateien, Modellverwaltung, Adapter-Speichern, Status-Heartbeats und den GPU-freien Benchmark ab.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

GitHub Actions führt diese Checks für Python 3.10, 3.11 und 3.12 aus. Die CI installiert absichtlich nicht die GPU-Trainingsabhängigkeiten.

---

## Requirements

- Python 3.10+
- NVIDIA GPU with CUDA (6+ GB VRAM)
- Linux for systemd integration (Ubuntu/Debian)
- HuggingFace account (only for license acceptance, no token needed for Gemma 4)

---

## License

MIT License - see [LICENSE](LICENSE)
