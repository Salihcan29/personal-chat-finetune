"""
Build ``data/processed/parsed.jsonl``, ``train.jsonl``, and ``valid.jsonl`` from WhatsApp exports.

Put ``*.txt`` exports in ``data/raw/``, set ``YOUR_NAME`` in ``config.py``, then:

  python prepare_dataset.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from scripts.build_dataset import (
    build_conversations,
    load_messages,
    save as save_conversations,
    sort_messages_chronologically,
    split_into_sessions,
    split_train_valid,
)
from scripts.parse_whatsapp import parse_all, save as save_parsed


def run() -> None:
    raw_dir = config.DATA_RAW
    if not raw_dir.is_dir() or not list(raw_dir.glob("*.txt")):
        raise FileNotFoundError(f"No .txt exports in {raw_dir}")

    print("Step 1 — parse WhatsApp exports")
    n_files = len(list(raw_dir.glob("*.txt")))
    messages = parse_all(raw_dir, config.YOUR_NAME)
    if not messages:
        raise RuntimeError(f"0 messages parsed. Check YOUR_NAME in config.py ({config.YOUR_NAME!r}).")
    messages = sort_messages_chronologically(messages)
    print(
        f"Merged {n_files} export file(s) → {len(messages):,} messages (chronological order)."
    )
    save_parsed(messages, config.PARSED_JSONL)

    print("\nStep 2 — build conversations")
    loaded = load_messages(config.PARSED_JSONL)
    sessions = split_into_sessions(loaded, config.GAP_HOURS)
    print(f"Sessions: {len(sessions):,}")
    convos = build_conversations(
        sessions,
        config.MIN_CHARS,
        config.MAX_MSG_CHARS,
        config.MIN_TURNS,
        config.MAX_TURNS,
    )
    if not convos:
        raise RuntimeError("No conversations passed filters. Loosen MIN_TURNS / etc. in config.py.")

    train, valid = split_train_valid(convos)
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    save_conversations(train, config.TRAIN_JSONL)
    save_conversations(valid, config.VALID_JSONL)
    print(f"Total conversations: {len(convos):,} | train: {len(train):,} | valid: {len(valid):,}")


if __name__ == "__main__":
    run()
