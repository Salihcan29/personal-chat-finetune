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


def split_into_sessions(messages, gap_hours=1):
    """Group messages into sessions based on time gaps between them."""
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


def session_to_turns(session, min_chars=10):
    """Merge consecutive same-sender messages into single turns."""
    turns = []
    for msg in session:
        if len(msg["text"]) < min_chars:
            continue
        role = "assistant" if msg["is_me"] else "user"
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"] += "\n" + msg["text"]
        else:
            turns.append({"role": role, "content": msg["text"]})
    return turns


def chunk_turns(turns, max_turns=30):
    """Split very long conversations into chunks of max_turns."""
    if len(turns) <= max_turns:
        return [turns]
    chunks = []
    for i in range(0, len(turns), max_turns):
        chunk = turns[i:i + max_turns]
        if len(chunk) >= 2:
            chunks.append(chunk)
    return chunks


def build_conversations(sessions, min_chars=10, max_turns=30):
    conversations = []

    for session in sessions:
        turns = session_to_turns(session, min_chars)

        # Must have at least one of your turns and at least 2 turns total
        if len(turns) < 2:
            continue
        if not any(t["role"] == "assistant" for t in turns):
            continue

        turns = turns[:max_turns]
        conversations.append({"messages": turns})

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


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/processed/parsed.jsonl")
    p.add_argument("--output_dir", default="data/processed")
    p.add_argument("--gap_hours", type=float, default=1.0)
    p.add_argument("--min_chars", type=int, default=10)
    p.add_argument("--max_turns", type=int, default=30)
    args = p.parse_args()

    messages = load_messages(args.input)
    sessions = split_into_sessions(messages, args.gap_hours)
    print(f"Found {len(sessions):,} conversation sessions")

    convos = build_conversations(sessions, args.min_chars, args.max_turns)
    train, valid = split_train_valid(convos)

    out = Path(args.output_dir)
    save(train, out / "train.jsonl")
    save(valid, out / "valid.jsonl")
    print(f"Total: {len(convos):,} | Train: {len(train):,} | Valid: {len(valid):,}")
