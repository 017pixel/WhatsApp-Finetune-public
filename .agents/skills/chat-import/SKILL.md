---
name: chat-import
description: Use when changing WhatsApp ZIP selection, parsing, media filtering or conversation pairs.
---

Build fixtures in pytest's tmp_path with zipfile and invented messages from A and B.
Never open local exports, logs, datasets or model directories. Ask for a synthetic reproducer.
Cover iOS and Android dates, multiline messages, omitted media and ambiguous ZIPs.
Check that a reply never uses context from another export.
Run `python3 -m pytest -q tests/test_parser.py tests/test_v2.py tests/test_main_manager.py`.
Compare `python3 benchmark.py --smoke --output /tmp/wa-smoke.json` before and after with synthetic inputs only.
Report pair counts and any changed parsing behavior.
