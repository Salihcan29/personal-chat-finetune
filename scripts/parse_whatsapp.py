import re
import json
from pathlib import Path
from datetime import datetime


PATTERNS = [
    re.compile(r"^\[(\d{1,2}[./]\d{1,2}[./]\d{2,4}),?\s+(\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AP]M)?)\]\s+([^:]+):\s(.+)$"),
    re.compile(r"^(\d{1,2}[./]\d{1,2}[./]\d{2,4}),?\s+(\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AP]M)?)\s+-\s+([^:]+):\s(.+)$"),
]

SYSTEM_PHRASES = [
    "messages and calls are end-to-end encrypted",
    "missed voice call",
    "missed video call",
    "changed the group",
    "added you",
    "left",
    "<media omitted>",
    "null",
    "you deleted this message",
    "this message was deleted",
]


def parse_line(line):
    for pattern in PATTERNS:
        m = pattern.match(line.strip())
        if m:
            date, time, sender, text = m.group(1), m.group(2), m.group(3).strip(), m.group(4).strip()
            return {"date": date, "time": time, "sender": sender, "text": text}
    return None


def is_system_message(text):
    t = text.lower()
    return any(phrase in t for phrase in SYSTEM_PHRASES)


def parse_file(path, your_name):
    messages = []
    current = None

    with open(path, encoding="utf-8") as f:
        for line in f:
            parsed = parse_line(line)
            if parsed:
                if current:
                    messages.append(current)
                if not is_system_message(parsed["text"]):
                    current = parsed
                else:
                    current = None
            elif current and line.strip():
                current["text"] += "\n" + line.strip()

    if current:
        messages.append(current)

    for m in messages:
        m["is_me"] = m["sender"].lower() == your_name.lower()

    return messages


def parse_all(input_dir, your_name):
    all_messages = []
    for path in sorted(Path(input_dir).glob("*.txt")):
        msgs = parse_file(path, your_name)
        all_messages.extend(msgs)
        print(f"  {path.name}: {len(msgs)} messages")
    return all_messages


def save(messages, output_path):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for m in messages:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(f"Saved {len(messages)} messages to {output_path}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", default="data/raw")
    p.add_argument("--output", default="data/processed/parsed.jsonl")
    p.add_argument("--your_name", required=True)
    args = p.parse_args()

    msgs = parse_all(args.input_dir, args.your_name)
    save(msgs, args.output)
