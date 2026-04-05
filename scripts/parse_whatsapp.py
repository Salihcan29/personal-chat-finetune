import re
import json
from pathlib import Path


PATTERNS = [
    re.compile(r"^\[(\d{1,2}[./]\d{1,2}[./]\d{2,4}),?\s+(\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AP]M)?)\]\s+([^:]+):\s(.+)$"),
    re.compile(r"^(\d{1,2}[./]\d{1,2}[./]\d{2,4}),?\s+(\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AP]M)?)\s+-\s+([^:]+):\s(.+)$"),
]

# Pure system/event messages — no sender, no content worth keeping
SYSTEM_PHRASES = [
    "messages and calls are end-to-end encrypted",
    "missed voice call",
    "missed video call",
    "changed the group",
    "added you",
    "left",
    "null",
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
    """One export file = one WhatsApp chat. ``chat_file`` is set so merges never mix threads."""
    path = Path(path)
    messages = []
    current = None

    with open(path, encoding="utf-8") as f:
        for line in f:
            parsed = parse_line(line)
            if parsed:
                if current:
                    messages.append(current)
                if is_system_message(parsed["text"]):
                    current = None
                else:
                    current = parsed
            elif current and line.strip():
                current["text"] += "\n" + line.strip()

    if current:
        messages.append(current)

    for m in messages:
        m["is_me"] = m["sender"].lower() == your_name.lower()
        m["chat_file"] = path.name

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
