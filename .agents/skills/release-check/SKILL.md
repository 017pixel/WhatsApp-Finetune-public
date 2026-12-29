---
name: release-check
description: Use before preparing a public release or reviewing files for accidental data exposure.
---

1. Check version.py, CHANGELOG.md and setup.md against the intended tag.
2. Run `python3 -m pytest -q` and both CLI entry points with `--version`. Report skipped GPU tests.
3. Inspect `git diff --cached --stat` and `git rev-list --objects HEAD` locally. Never paste private paths or data into chat.
4. Stop on exports, logs, model weights, credentials, personal metadata or non-synthetic fixtures. Ignoring a file does not remove its history.
5. Check release attachments and the source archive. Never upload training outputs. Publish only with explicit permission.
