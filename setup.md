# Setup Guide

Installation and first run instructions for WhatsApp Finetune.

## Requirements

- **Python 3.10+** with pip
- **NVIDIA GPU** with CUDA (6+ GB VRAM recommended)
- **Linux** (Ubuntu/Debian) for systemd integration; macOS for parsing and chatting only
- **HuggingFace account** - needed only once to accept the Gemma license on huggingface.co

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/017pixel/WhatsApp-Finetune-public.git
cd WhatsApp-Finetune-public
```

### 2. Install Dependencies

Use the project environment so training and chat always use the same tested packages:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

The scripts switch to `venv/` automatically on start, even without an activated environment. A manual install without venv also works:

```bash
pip install -r requirements.txt
```

### 3. Accept the Gemma License

Visit [huggingface.co/google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it) and accept the license agreement. You only need to do this once per HuggingFace account.

No API token is required since Gemma 4 uses the Apache 2.0 license.

### 4. Verify Installation

```bash
python -c "from unsloth import FastLanguageModel; print('OK')"
```

If this prints `OK` without errors, everything is set up.

## First Training Run

### Prepare Your Chat Data

1. Export a WhatsApp chat as `.zip` (WhatsApp > Chat > Export Chat > Without Media)
2. Place the `.zip` file in the `chats/` directory:

```bash
cp "WhatsApp Chat - My Chat.zip" chats/
```

### Start the Manager

```bash
python main_manager.py
```

You will see the interactive menu:

```
  [1] Chat starten (mit trainiertem Modell)
  [2] Training starten (neuer Chat -> neues Modell)
  [3] Training-Status anzeigen
  [4] Modelle verwalten (loschen)
  [5] Beenden
  [6] SoftClose (TUI beenden, Modelltraining läuft weiter)
  [7] Hilfe (Anleitung und wichtige Befehle)
```

### Run Training

1. Select `[2] Training starten`
2. Select one or more chat files (comma-separated: `1,2,3` or `a` for all)
3. Select the target person (the person whose writing style to learn)
4. Enter a model name or accept the default
5. Adjust training parameters or accept defaults
6. Confirm to start

The training will run as a systemd service on Linux, or directly if systemd is not available.

### Check Progress

```bash
python main_manager.py --status   # Einmaliger Schnappschuss
python main_manager.py --watch    # Live-Aktualisierung
```

This shows a progress bar with step count, loss, and ETA.

### Chat with Your Model

Once training completes (status becomes `completed`):

1. Start the manager: `python main_manager.py`
2. Select `[1] Chat starten`
3. Choose your trained model from the list
4. Start chatting

Commands during chat:
- `/exit` - End the conversation
- `/clear` - Reset chat history

## Standalone Script Usage

For advanced users, the underlying training script can be used directly:

```bash
# Full pipeline from a single zip
python whatsapp_finetune.py --zip "chat.zip" --name "Target Name"

# Parse only (inspect dataset without training)
python whatsapp_finetune.py --zip "chat.zip" --name "Target Name" --parse-only

# Resume chat with existing adapter
python whatsapp_finetune.py --zip "chat.zip" --chat-only

# Config-based training (for automation)
python whatsapp_finetune.py --config training_config.json --background
```

## Troubleshooting

### ImportError: No module named 'unsloth'

Install manually:

```bash
pip install unsloth
```

### CUDA not available

Ensure NVIDIA drivers and CUDA toolkit are installed:

```bash
nvidia-smi
```

### Out of memory during training

Reduce batch size or use fewer gradient accumulation steps:

```bash
python main_manager.py
# Then in the training wizard, reduce Batch Size to 2 and Grad Accum to 2
```

### Systemd service not starting

Install the service manually:

```bash
sudo cp service/whatsapp-finetune@.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl start whatsapp-finetune@<model_name>
```

### Training produces poor results

Possible causes and fixes:
- **Too few training pairs**: Use chats with more messages. Minimum ~200 pairs recommended
- **Overfitting**: Reduce epochs to 1, increase LoRA dropout to 0.1
- **Wrong target person**: Verify the correct name was selected in the wizard
- **Poor German output**: Ensure the OpenAssistant-DE mix was downloaded successfully

## Running Tests

```bash
python -m pytest tests/ -v
```

All 44 tests should pass before committing changes.
