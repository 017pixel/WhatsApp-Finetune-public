# How It Works in Detail

Architecture, data flow, and training internals of WhatsApp Finetune.

## Architecture Overview

The project consists of two main scripts:

| Script | Purpose | Lines |
|--------|---------|-------|
| `main_manager.py` | Interactive terminal menu, training wizard, model manager, chat interface, help | ~1400 |
| `whatsapp_finetune.py` | WhatsApp parser, dataset builder, QLoRA training engine | ~1300 |

## Data Flow

```
chats/*.zip
    │
    ├─ extract_chat_from_zip()
    │   Opens ZIP, finds _chat.txt, returns raw text
    │
    ├─ parse_messages()
    │   Regex: \[(\d{2}\.\d{2}\.\d{2}, \d{2}:\d{2}:\d{2})\] ([^:]+): (.+)
    │   Multi-line handling: lines without timestamp prefix are appended to previous message
    │
    ├─ filter_media()
    │   Removes messages containing "weggelassen" (media placeholders)
    │
    ├─ detect_participants()
    │   Returns unique senders sorted by message count
    │
    ├─ build_conversation_pairs()
    │   Creates two types of training pairs:
    │   - Single-turn: direct message → response
    │   - Multi-turn: 2-message context → response
    │
    ├─ load_openassistant_de()
    │   Downloads German conversations from OpenAssistant dataset
    │   Fallback: hardcoded German Q&A pairs if download fails
    │
    ├─ build_dataset()
    │   Combines chat pairs with ~8% general German text
    │   Splits: 80% train, 10% validation, 10% test
    │
    └─ format_gemma()
        Wraps pairs in Gemma chat template:
        <bos><start_of_turn>user\n{input}<end_of_turn>\n<start_of_turn>model\n{output}<end_of_turn>
```

## Training Pipeline (whatsapp_finetune.py)

### 1. Model Loading

```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/gemma-4-E2B-it",
    max_seq_length=512,
    dtype=None,           # Auto-detect (bf16 preferred, float16 fallback)
    load_in_4bit=True,    # NF4 quantization with double quantization
)
```

### 2. LoRA Configuration

```python
model = FastLanguageModel.get_peft_model(
    model,
    r=16,                                    # LoRA rank
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",   # Attention layers
        "gate_proj", "up_proj", "down_proj",       # MLP layers
    ],
    lora_alpha=32,                           # Scaling factor (2x rank)
    lora_dropout=0.05,                       # Regularization
    bias="none",
    use_gradient_checkpointing="unsloth",    # Memory optimization
)
```

### 3. Training with SFTTrainer

Uses HuggingFace TRL's `SFTTrainer` - supervised fine-tuning on formatted text.

```
TrainingArguments(
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,        # Effective batch = 16
    num_train_epochs=1,                   # Single epoch prevents overfitting
    learning_rate=2e-4,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    optim="adamw_8bit",                   # Memory-efficient optimizer
    bf16=True or fp16=True,               # Auto-detected
)
```

Training progress is logged via a custom `TrainerCallback` that writes `training_status.json` every few steps. This file is read by `main_manager.py --status` to display live progress.

### 4. T4 GPU Workaround

Older GPUs like Tesla T4 do not support bfloat16. Activations in Gemma models can overflow float16's max value (65504).

```python
if not torch.cuda.is_bf16_supported():
    dtype = torch.float16      # already used while loading
```

`_resolve_dtype()` decides the dtype before loading. A later `model.to()` is forbidden for 4-bit models and would crash.

### 5. Adapter Saving

Only LoRA weights and the tokenizer are saved, not the full model:

```
models/<name>/adapter/
├── adapter_config.json       # LoRA configuration
├── adapter_model.safetensors # Weight deltas
├── tokenizer files           # tokenizer.json, tokenizer_config.json, ...
└── finetune_config.json      # Training config for reproducibility
```

## Model Manager (main_manager.py)

### Training Wizard Flow

```
1. Scan chats/*.zip files
2. User selects multiple chats (comma-separated input)
3. Parse all selected chats -> extract all unique participants
4. Show participant list with count per chat
   - Participants present in ALL selected chats are highlighted
   - Participants in only some chats shown dimmed with warning
5. User selects target person
6. Validation: target must exist in all selected chats (or user confirms override)
7. User enters model name (default: <Name>_<timestamp>)
8. Training parameters (epochs, LR, LoRA rank, batch size)
9. Summary display with all selections
10. Training started via systemd service (or direct fallback)
```

### Model Storage

Each trained model has its own directory under `models/`:

```json
// meta.json
{
  "model_name": "PersonB_2026-05-31_18.30",
  "display_name": "PersonB -- 31.05.2026 18:30",
  "target_person": "Person B",
  "created": "2026-05-31T18:30:00",
  "training_status": "completed",
  "chats_used": ["demo.zip", "freunde.zip"],
  "participants_found": ["Person B", "PersonA", "PersonC"],
  "training_config": {
    "epochs": 1,
    "lr": 0.0002,
    "lora_r": 16,
    "batch_size": 4
  },
  "stats": {
    "total_pairs": 5809,
    "final_loss": 0.45
  }
}
```

```json
// training_status.json (live during training)
{
  "status": "training",
  "current_step": 45,
  "total_steps": 100,
  "current_loss": 0.82,
  "elapsed_seconds": 1234,
  "eta_seconds": 1500,
  "progress_pct": 45.0
}
```

### Chat Interface

When starting a chat:

1. LoRA adapter loaded directly from `models/<name>/adapter/` via `FastLanguageModel.from_pretrained(adapter_dir)`
2. Model set to inference mode: `FastLanguageModel.for_inference()`
3. Prompt built in the exact training format (`build_chat_prompt`), because Gemma4 processors in `apply_chat_template` use different special tokens and the adapter would lose its style
4. Interactive loop with full session history

Generation parameters:

```python
model.generate(
    prompt,
    max_new_tokens=150,
    temperature=0.7,
    top_p=0.9,
    do_sample=True,
)
```

Session history is maintained as a list of `{role, content}` dicts, limited to the last 20 turns (40 messages).

## Systemd Integration

### Service Template

```ini
[Unit]
Description=WhatsApp Finetune - %I
After=network.target
StartLimitIntervalSec=3600
StartLimitBurst=3

[Service]
Type=simple
User=<detected_user>
WorkingDirectory=<project_dir>
ExecStart=python main_manager.py --train-background %I
Restart=on-failure
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
```

### Lifecycle

1. `main_manager.py` training wizard creates model directory + training config
2. Systemd service generated dynamically with user's paths
3. `sudo systemctl daemon-reload && sudo systemctl start whatsapp-finetune@<name>`
4. Service calls `--train-background <name>` which runs the full training pipeline
5. Training writes `training_status.json` updates during training
6. On completion: meta.json status set to `completed`, service stops automatically
7. On failure: meta.json status set to `failed`, error logged to journal

## Anti-Catastrophic Forgetting

Fine-tuning a model on narrow data (WhatsApp chat styles) risks losing the model's general knowledge. Countermeasures:

| Method | Implementation |
|--------|----------------|
| **Data Mix** | 5-10% general German conversations from OpenAssistant |
| **Low Rank** | LoRA rank 16 limits how much the model can diverge |
| **Single Epoch** | One pass through the data prevents overfitting |
| **Dropout** | 0.05 LoRA dropout adds regularization |
| **Validation Monitoring** | Validation loss tracked every epoch fraction |

## Key Design Decisions

### Why Gemma 4 E2B?

- **Apache 2.0 license** -- No HuggingFace token required, unlike Gemma 2/3
- **2.3B effective parameters** -- Runs on consumer GPUs (6-8 GB VRAM)
- **140+ languages** -- Strong German support, unlike Gemma 2 2B (English only)
- **128K context window** -- Far more than needed for WhatsApp messages

### Why Unsloth?

- 2-5x faster training than standard HuggingFace
- Built-in 4-bit quantization and memory optimizations
- Pre-quantized models available on HuggingFace
- Gradient checkpointing with custom CUDA kernels

### Why LoRA Instead of Full Fine-Tuning?

- **120 MB** adapter vs. **~2.5 GB** full model
- Can train on 6 GB VRAM vs. 20+ GB for full
- Multiple adapters can be stored and switched (one per person)
- Lower risk of catastrophic forgetting due to limited parameter updates

### Why Single File Scripts?

Both scripts are single files by design. This keeps the project simple, easy to copy between machines, and avoids complex package structures. No `src/`, `lib/`, or multi-module imports.
