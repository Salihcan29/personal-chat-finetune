from __future__ import annotations

import json
import random
import re
from pathlib import Path
from datetime import datetime, timedelta


def load_messages(path):
    messages = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            messages.append(json.loads(line))
    return messages


def parse_timestamp(msg):
    date_str = msg["date"]
    time_str = msg["time"].strip()
    for date_fmt in ["%m/%d/%y", "%d/%m/%y", "%m/%d/%Y", "%d/%m/%Y", "%d.%m.%Y", "%d.%m.%y"]:
        for time_fmt in ["%I:%M %p", "%H:%M:%S", "%H:%M", "%I:%M:%S %p"]:
            try:
                return datetime.strptime(f"{date_str} {time_str}", f"{date_fmt} {time_fmt}")
            except ValueError:
                continue
    return None


def sort_messages_chronologically(messages):
    """
    Merge multiple chat exports into one timeline. Required when ``data/raw/`` has several
    ``*.txt`` files so session boundaries use real time gaps, not file order.
    """
    return [
        m
        for _, m in sorted(
            enumerate(messages),
            key=lambda ix_m: (
                parse_timestamp(ix_m[1]) is None,
                parse_timestamp(ix_m[1]) or datetime.min,
                ix_m[0],
            ),
        )
    ]


def split_into_sessions(messages, gap_hours=1.0, max_session_hours=None):
    """
    Group messages into sessions.

    - **gap_hours**: if silence between two consecutive messages exceeds this, start a
      new session (end of a lull).
    - **max_session_hours**: cap wall-clock length of one session. Without this, a
      chain where someone replies every 40 minutes can stay ``gap_hours``-legal for
      many hours and become one bogus “conversation”. Set e.g. 1.0–2.0 in ``config``.
    """
    sessions, current = [], []

    for msg in messages:
        if not current:
            current.append(msg)
            continue

        prev_ts = parse_timestamp(current[-1])
        curr_ts = parse_timestamp(msg)
        first_ts = parse_timestamp(current[0])

        if prev_ts and curr_ts and (curr_ts - prev_ts) > timedelta(hours=gap_hours):
            sessions.append(current)
            current = [msg]
            continue

        if (
            max_session_hours is not None
            and first_ts is not None
            and curr_ts is not None
            and (curr_ts - first_ts) > timedelta(hours=max_session_hours)
        ):
            sessions.append(current)
            current = [msg]
            continue

        current.append(msg)

    if current:
        sessions.append(current)

    return sessions


def _is_media_only_line(s: str) -> bool:
    t = s.strip()
    if not t:
        return False
    cf = t.casefold()
    return cf in ("[görsel]", "<media omitted>")


def _collapse_duplicate_media_lines(content: str) -> str:
    """Collapse consecutive media-only lines when same-role messages are merged."""
    lines = content.split("\n")
    out: list[str] = []
    prev_media = False
    for line in lines:
        if _is_media_only_line(line):
            if not prev_media:
                out.append(line.strip())
            prev_media = True
        else:
            prev_media = False
            out.append(line)
    return "\n".join(out).strip()


def session_to_turns(session, min_chars=2, max_msg_chars=500):
    """
    Merge consecutive same-sender messages into single turns.

    - min_chars=2: keeps short but meaningful messages like "d", "ok", emojis, "Nasıl"
    - max_msg_chars: drops pastes/articles that are clearly not chat messages
    - Emojis are always preserved
    """
    turns = []
    for msg in session:
        text = msg["text"].strip()

        # Drop truly empty messages
        if not text:
            continue

        # Drop excessively long messages (pastes, articles)
        if len(text) > max_msg_chars:
            continue

        if len(text) < min_chars:
            continue

        role = "assistant" if msg["is_me"] else "user"

        if turns and turns[-1]["role"] == role:
            turns[-1]["content"] = _collapse_duplicate_media_lines(
                turns[-1]["content"] + "\n" + text
            )
        else:
            turns.append({"role": role, "content": text})

    return turns


def build_conversations(sessions, min_chars=2, max_msg_chars=500, min_turns=6, max_turns=30):
    """
    Build one training row per WhatsApp session (after ``session_to_turns``).

    Roles: ``assistant`` = you, ``user`` = peer. Truncation is only ``turns[:max_turns]``
    (tail). Never ``turns[k:]`` for ``k > 0``.

    Rows **must start with ``user``** (no ``assistant``-first examples). Do not merge your
    lines into ``user``. Sessions whose first turn is you are **skipped** entirely.
    """
    conversations = []

    for session in sessions:
        turns = session_to_turns(session, min_chars, max_msg_chars)

        # Drop sessions that are too short
        if len(turns) < min_turns:
            continue

        # Must have at least one of your turns
        if not any(t["role"] == "assistant" for t in turns):
            continue

        prefix = turns[:max_turns]
        if not prefix or prefix[0]["role"] != "user":
            continue

        conversations.append({"messages": prefix})

    return conversations


def split_train_valid(conversations, valid_ratio=0.05, seed=42):
    random.seed(seed)
    shuffled = conversations[:]
    random.shuffle(shuffled)
    split = max(1, int(len(shuffled) * valid_ratio))
    return shuffled[split:], shuffled[:split]


def save(conversations, output_path):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for c in conversations:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"Saved {len(conversations)} conversations to {output_path}")
