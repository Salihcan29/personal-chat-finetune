import json
import random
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


def split_into_sessions(messages, gap_hours=1):
    """Group messages into sessions based on time gaps."""
    sessions, current = [], []

    for msg in messages:
        if not current:
            current.append(msg)
            continue

        prev_ts = parse_timestamp(current[-1])
        curr_ts = parse_timestamp(msg)

        if prev_ts and curr_ts and (curr_ts - prev_ts) > timedelta(hours=gap_hours):
            sessions.append(current)
            current = [msg]
        else:
            current.append(msg)

    if current:
        sessions.append(current)

    return sessions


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
            turns[-1]["content"] += "\n" + text
        else:
            turns.append({"role": role, "content": text})

    return turns


def build_conversations(sessions, min_chars=2, max_msg_chars=500, min_turns=6, max_turns=30):
    conversations = []

    for session in sessions:
        turns = session_to_turns(session, min_chars, max_msg_chars)

        # Drop sessions that are too short
        if len(turns) < min_turns:
            continue

        # Must have at least one of your turns
        if not any(t["role"] == "assistant" for t in turns):
            continue

        # Start from the first user turn so conversations have proper context
        while turns and turns[0]["role"] == "assistant":
            turns = turns[1:]

        # Re-check length after trimming
        if len(turns) < min_turns:
            continue

        conversations.append({"messages": turns[:max_turns]})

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
