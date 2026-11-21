---
name: code-index
description: Use when locating classes, methods, or functions inside large Python source files (such as omnivoice_interface.py, tts_engine.py, home_interface.py, processor.py, speaker_diarization.py) before calling read_file, to jump directly to exact StartLine..EndLine ranges and avoid reading whole multi-thousand-line files
---

# Code Index (AST Line-Range Map)

## Overview

Cut file-read input tokens by 80-95% on monolithic files. Read `.agents/CODE_INDEX.md` or query `scripts/build_code_index.py` for exact `StartLine-EndLine` before reading any file >500 lines.

## When to Use

- Target file >500 lines (`omnivoice_interface.py` 8535L, `tts_engine.py` 4832L, `home_interface.py` 2741L, `processor.py` 2729L, `ytdlp_interface.py` 2302L, `speaker_diarization.py` 1840L, `auto_pipeline_interface.py` 1739L, `visual_speaker_verifier.py` 1199L).
- Looking up where a class or method is defined and its exact line span.

## Commands

Query symbol by substring (0 LLM tokens, instant AST lookup):
```powershell
.\venv\Scripts\python.exe .agents/skills/code-index/scripts/build_code_index.py --query <symbol_name>
```

Rebuild `.agents/CODE_INDEX.md` after structural edits:
```powershell
.\venv\Scripts\python.exe .agents/skills/code-index/scripts/build_code_index.py
```

## Rules

1. NEVER read >250 lines of a >1000-line file to "find" a method. Run `--query <symbol>` or check `.agents/CODE_INDEX.md` first, then pass exact `StartLine` and `EndLine` to `read_file`.
2. When `graphify-out/graph.json` exists and question is cross-file architecture ("what calls X"), use `graphify` query with `--budget 1500`.
