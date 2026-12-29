#!/usr/bin/env python3
"""Reproduzierbare Smoke- und Modell-Benchmarks für WhatsApp Finetune.

Der Standardlauf benötigt keine GPU und keine ML-Abhängigkeiten. Optionale
Hugging-Face-Modelle werden nur geladen, wenn sie mit ``--model`` angegeben
werden. Damit lassen sich kleine Modelle unter identischen Prompts vergleichen.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

from version import __version__
from whatsapp_finetune import (
    build_conversation_pairs,
    build_dataset,
    detect_participants,
    filter_media,
    parse_messages,
    resolve_chat_paths,
    extract_chat_from_zip,
)


DEFAULT_PROMPTS = [
    "Was steht heute bei dir an?",
    "Kannst du mir kurz antworten?",
]

SYNTHETIC_CHAT = "\n".join(
    f"[{i % 28 + 1:02d}.05.25, {10 + i // 60:02d}:{i % 60:02d}:00] "
    f"{'PersonA' if i % 2 == 0 else 'PersonB'}: Nachricht {i}"
    for i in range(120)
)


def _timed(callable_, *args, **kwargs):
    started = time.perf_counter()
    value = callable_(*args, **kwargs)
    return value, time.perf_counter() - started


def run_core_benchmark(chat_paths: list[str] | None = None, target_name: str | None = None) -> dict:
    """Misst Parser, Pair-Building und Dataset-Split ohne GPU."""
    started = time.perf_counter()
    sources = []
    if chat_paths:
        for path in resolve_chat_paths(chat_paths):
            raw, chat_file = extract_chat_from_zip(path, silent=True)
            sources.append((Path(path).name, chat_file, raw))
    else:
        sources.append(("synthetic", "_chat.txt", SYNTHETIC_CHAT))

    all_pairs = []
    chat_stats = []
    parse_seconds = 0.0
    pair_seconds = 0.0
    for filename, chat_file, raw in sources:
        messages, elapsed = _timed(parse_messages, raw)
        parse_seconds += elapsed
        clean = filter_media(messages)
        selected_target = target_name or (detect_participants(clean)[0] if clean else "")
        pairs, elapsed = _timed(build_conversation_pairs, clean, selected_target, 2)
        pair_seconds += elapsed
        all_pairs.extend(pairs)
        chat_stats.append(
            {
                "filename": filename,
                "chat_file": chat_file,
                "messages": len(messages),
                "clean_messages": len(clean),
                "pairs": len(pairs),
                "target": selected_target,
            }
        )

    dataset_error = None
    if all_pairs:
        dataset, elapsed = _timed(build_dataset, all_pairs, [], 0.0, 42, False)
        train, val, test = dataset
    else:
        elapsed = 0.0
        train, val, test = [], [], []
        dataset_error = "Keine Antwortpaare für den gewählten Benchmark-Teilnehmer gefunden."
    total_messages = sum(item["messages"] for item in chat_stats)
    total_pairs = len(all_pairs)
    total_seconds = time.perf_counter() - started
    result = {
        "messages": total_messages,
        "pairs": total_pairs,
        "status": "ok" if all_pairs else "no_pairs",
        "splits": {"train": len(train), "val": len(val), "test": len(test)},
        "chats": chat_stats,
        "timings_seconds": {
            "parse": round(parse_seconds, 6),
            "pairs": round(pair_seconds, 6),
            "dataset": round(elapsed, 6),
            "total": round(total_seconds, 6),
        },
        "throughput": {
            "messages_per_second": round(total_messages / max(total_seconds, 1e-9), 2),
            "pairs_per_second": round(total_pairs / max(total_seconds, 1e-9), 2),
        },
    }
    if dataset_error:
        result["dataset_error"] = dataset_error
    return result


def benchmark_models(model_names: list[str], prompts: list[str], max_new_tokens: int, device: str) -> list[dict]:
    """Vergleicht optionale Transformers-Modelle, ohne sie beim Import zu laden."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        return [{"model": name, "status": "skipped", "error": f"ML-Abhängigkeit fehlt: {exc}"} for name in model_names]

    resolved_device = device
    if resolved_device == "auto":
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"

    results = []
    for model_name in model_names:
        started = time.perf_counter()
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForCausalLM.from_pretrained(model_name)
            model.to(resolved_device)
            model.eval()
            load_seconds = time.perf_counter() - started
            latencies = []
            generated_tokens = []
            for prompt in prompts:
                inputs = tokenizer(prompt, return_tensors="pt").to(resolved_device)
                generation_started = time.perf_counter()
                with torch.inference_mode():
                    output = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                elapsed = time.perf_counter() - generation_started
                latencies.append(elapsed)
                generated_tokens.append(max(0, output.shape[-1] - inputs["input_ids"].shape[-1]))
            total_generated = sum(generated_tokens)
            total_generation = sum(latencies)
            results.append(
                {
                    "model": model_name,
                    "status": "ok",
                    "device": resolved_device,
                    "load_seconds": round(load_seconds, 3),
                    "prompt_count": len(prompts),
                    "latency_seconds": round(statistics.mean(latencies), 3) if latencies else 0,
                    "latency_min_seconds": round(min(latencies), 3) if latencies else 0,
                    "tokens_per_second": round(total_generated / max(total_generation, 1e-9), 2),
                    "generated_tokens": total_generated,
                }
            )
            del model
            if resolved_device.startswith("cuda"):
                torch.cuda.empty_cache()
        except Exception as exc:
            results.append({"model": model_name, "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GPU-freier Smoke-Test und optionaler Modellvergleich")
    parser.add_argument("--chat", dest="chat_paths", action="append", help="ZIP-Chat, wiederholbar")
    parser.add_argument("--chats", dest="chat_paths_many", nargs="+", help="Mehrere ZIPs oder Verzeichnisse")
    parser.add_argument("--name", dest="target_name", help="Teilnehmer für die Paarbildung")
    parser.add_argument("--model", action="append", dest="models", help="Transformers-Modell, wiederholbar")
    parser.add_argument("--prompt", action="append", dest="prompts", help="Benchmark-Prompt, wiederholbar")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--smoke", action="store_true", help="Nur den schnellen Core-Benchmark ausführen")
    parser.add_argument("--output", type=Path, help="JSON-Ergebnisdatei")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.max_new_tokens < 1:
        print("--max-new-tokens muss größer als 0 sein.", file=sys.stderr)
        return 2
    chat_paths = (args.chat_paths or []) + (args.chat_paths_many or [])
    result = {
        "version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "core": run_core_benchmark(chat_paths or None, target_name=args.target_name),
    }
    if args.models and not args.smoke:
        result["models"] = benchmark_models(args.models, args.prompts or DEFAULT_PROMPTS, args.max_new_tokens, args.device)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
