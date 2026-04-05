"""
Build ``data/processed/parsed_by_chat/*.jsonl``, ``train.jsonl``, and ``valid.jsonl`` from WhatsApp exports.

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
    save as save_conversations,
    sort_messages_chronologically,
    split_into_sessions,
    split_train_valid,
)
from scripts.parse_whatsapp import parse_file, save as save_parsed


def run() -> None:
    raw_dir = config.DATA_RAW
    paths = sorted(raw_dir.glob("*.txt")) if raw_dir.is_dir() else []
    if not paths:
        raise FileNotFoundError(f"No .txt exports in {raw_dir}")

    print("Step 1 — parse WhatsApp exports (one file = one chat; no merged parsed dump)")
    per_file_messages: list[list[dict]] = []
    total_msgs = 0
    for path in paths:
        msgs = parse_file(path, config.YOUR_NAME)
        print(f"  {path.name}: {len(msgs):,} messages")
        per_file_messages.append(msgs)
        total_msgs += len(msgs)

    if total_msgs == 0:
        raise RuntimeError(f"0 messages parsed. Check YOUR_NAME in config.py ({config.YOUR_NAME!r}).")
    print(f"Total: {total_msgs:,} messages across {len(paths)} file(s).")

    parsed_dir = config.PARSED_BY_CHAT_DIR
    parsed_dir.mkdir(parents=True, exist_ok=True)
    for stale in parsed_dir.glob("*.jsonl"):
        stale.unlink()
    for path, msgs in zip(paths, per_file_messages):
        out = parsed_dir / f"{path.stem}.jsonl"
        save_parsed(msgs, out)

    print("\nStep 2 — build conversations (sessions only within each chat file)")
    gap_hours = config.GAP_MINUTES / 60.0
    span_note = (
        f"span≤{config.MAX_SESSION_HOURS}h cap"
        if config.MAX_SESSION_HOURS is not None
        else "no span cap"
    )

    all_convos: list[dict] = []
    session_count = 0
    for msgs in per_file_messages:
        if not msgs:
            continue
        msgs = sort_messages_chronologically(msgs)
        sessions = split_into_sessions(
            msgs,
            gap_hours=gap_hours,
            max_session_hours=config.MAX_SESSION_HOURS,
        )
        session_count += len(sessions)
        all_convos.extend(
            build_conversations(
                sessions,
                config.MIN_CHARS,
                config.MAX_MSG_CHARS,
                config.MIN_TURNS,
                config.MAX_TURNS,
            )
        )

    print(
        f"Sessions: {session_count:,} "
        f"(per export file; silence>{config.GAP_MINUTES}min → new session; {span_note})"
    )
    convos = all_convos
    if not convos:
        raise RuntimeError("No conversations passed filters. Loosen MIN_TURNS / etc. in config.py.")

    train, valid = split_train_valid(convos)
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    save_conversations(train, config.TRAIN_JSONL)
    save_conversations(valid, config.VALID_JSONL)
    print(f"Total conversations: {len(convos):,} | train: {len(train):,} | valid: {len(valid):,}")


if __name__ == "__main__":
    run()
