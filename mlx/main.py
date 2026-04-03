"""
mlx/main.py — full pipeline for Apple Silicon (MLX)

Steps:
    1. Parse WhatsApp exports
    2. Build training dataset
    3. Train with LoRA via MLX

Usage:
    python mlx/main.py
    python mlx/main.py --name Ahmet --epochs 5 --skip-parse
"""

import argparse
import json
import random
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────

ROOT = Path(__file__).parent.parent  # project root, works regardless of cwd

YOUR_NAME     = "salihcan"
RAW_DIR       = str(ROOT / "data/raw")
DATA_DIR      = str(ROOT / "data/processed")
ADAPTER_PATH  = str(ROOT / "checkpoints/adapters")
MODEL_ID      = "mlx-community/Qwen3.5-0.8B-MLX-4bit"

GAP_HOURS     = 1
MIN_CHARS     = 10
MAX_MSG_CHARS = 500
MAX_TURNS     = 30

EPOCHS        = 3
LEARNING_RATE = 2e-4
LORA_LAYERS   = 8
BATCH_SIZE    = 1
MAX_SEQ_LEN   = 1024

# ── Parse ─────────────────────────────────────────────────────────────────────

import re

PATTERNS = [
    re.compile(r"^\[(\d{1,2}[./]\d{1,2}[./]\d{2,4}),?\s+(\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AP]M)?)\]\s+([^:]+):\s(.+)$"),
    re.compile(r"^(\d{1,2}[./]\d{1,2}[./]\d{2,4}),?\s+(\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AP]M)?)\s+-\s+([^:]+):\s(.+)$"),
]
SYSTEM_PHRASES = [
    "messages and calls are end-to-end encrypted",
    "missed voice call", "missed video call",
    "changed the group", "added you", "left",
    "<media omitted>", "null",
    "you deleted this message", "this message was deleted",
]

def parse_line(line):
    for p in PATTERNS:
        m = p.match(line.strip())
        if m:
            return {"date": m.group(1), "time": m.group(2), "sender": m.group(3).strip(), "text": m.group(4).strip()}
    return None

def parse_all(raw_dir, your_name):
    all_messages = []
    for path in sorted(Path(raw_dir).glob("*.txt")):
        messages, current = [], None
        with open(path, encoding="utf-8") as f:
            for line in f:
                parsed = parse_line(line)
                if parsed:
                    if current:
                        messages.append(current)
                    current = parsed if not any(p in parsed["text"].lower() for p in SYSTEM_PHRASES) else None
                elif current and line.strip():
                    current["text"] += "\n" + line.strip()
        if current:
            messages.append(current)
        for m in messages:
            m["is_me"] = m["sender"].lower() == your_name.lower()
        print(f"  {path.name}: {len(messages):,} messages")
        all_messages.extend(messages)
    return all_messages

# ── Build dataset ─────────────────────────────────────────────────────────────

def parse_timestamp(msg):
    date_str, time_str = msg["date"], msg["time"].strip()
    for dfmt in ["%m/%d/%y", "%d/%m/%y", "%m/%d/%Y", "%d/%m/%Y", "%d.%m.%Y", "%d.%m.%y"]:
        for tfmt in ["%I:%M %p", "%H:%M:%S", "%H:%M", "%I:%M:%S %p"]:
            try:
                return datetime.strptime(f"{date_str} {time_str}", f"{dfmt} {tfmt}")
            except ValueError:
                continue
    return None

def split_into_sessions(messages, gap_hours=1):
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

def session_to_turns(session, min_chars=10, max_msg_chars=500):
    turns = []
    for msg in session:
        if len(msg["text"]) < min_chars or len(msg["text"]) > max_msg_chars:
            continue
        role = "assistant" if msg["is_me"] else "user"
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"] += "\n" + msg["text"]
        else:
            turns.append({"role": role, "content": msg["text"]})
    return turns

def build_conversations(sessions, min_chars=10, max_msg_chars=500, max_turns=30):
    conversations = []
    for session in sessions:
        turns = session_to_turns(session, min_chars, max_msg_chars)
        if len(turns) < 2:
            continue
        if not any(t["role"] == "assistant" for t in turns):
            continue
        conversations.append({"messages": turns[:max_turns]})
    return conversations

# ── Train ─────────────────────────────────────────────────────────────────────

def train(data_dir, adapter_path, iters, lr, lora_layers, batch_size, max_seq_len):
    Path(adapter_path).mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "mlx_lm", "lora",
        "--model",           MODEL_ID,
        "--train",
        "--data",            data_dir,
        "--iters",           str(iters),
        "--batch-size",      str(batch_size),
        "--num-layers",      str(lora_layers),
        "--learning-rate",   str(lr),
        "--adapter-path",    adapter_path,
        "--max-seq-length",  str(max_seq_len),
        "--steps-per-eval",  "200",
        "--save-every",      "200",
        "--seed",            "42",
    ]
    return subprocess.run(cmd).returncode == 0

# ── Main ──────────────────────────────────────────────────────────────────────

def main(args):
    out = Path(args.data_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Step 1 — Parse
    if not args.skip_parse:
        print("── Step 1: Parse ─────────────────────────")
        raw_path = Path(args.raw_dir)
        if not raw_path.exists() or not list(raw_path.glob("*.txt")):
            print(f"ERROR: No .txt files found in '{args.raw_dir}'")
            print("Make sure you're running from the project root:")
            print("  python mlx/main.py")
            sys.exit(1)
        messages = parse_all(args.raw_dir, args.name)
        if not messages:
            print(f"ERROR: 0 messages parsed. Check that --name '{args.name}' matches the chat exactly.")
            sys.exit(1)
        with open(out / "parsed.jsonl", "w", encoding="utf-8") as f:
            for m in messages:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        mine = sum(1 for m in messages if m["is_me"])
        print(f"Total: {len(messages):,}  |  Yours: {mine:,}\n")
        if mine == 0:
            print(f"WARNING: 0 messages matched name '{args.name}'. Check spelling.")
    else:
        print("── Step 1: Parse (skipped) ───────────────")
        parsed_path = out / "parsed.jsonl"
        if not parsed_path.exists():
            print(f"ERROR: {parsed_path} not found. Run without --skip-parse first.")
            sys.exit(1)
        with open(parsed_path, encoding="utf-8") as f:
            messages = [json.loads(l) for l in f]
        print(f"Loaded {len(messages):,} messages from existing parsed.jsonl\n")

    # Step 2 — Build dataset
    print("── Step 2: Build dataset ─────────────────")
    sessions = split_into_sessions(messages, args.gap_hours)
    convos   = build_conversations(sessions, args.min_chars, args.max_msg_chars, args.max_turns)

    if not convos:
        print("ERROR: No conversations built. Possible reasons:")
        print(f"  - --name '{args.name}' doesn't match any sender in the chat")
        print(f"  - All messages were filtered by --min_chars {args.min_chars} or --max_msg_chars {args.max_msg_chars}")
        sys.exit(1)

    random.seed(42)
    random.shuffle(convos)
    split        = max(1, int(len(convos) * 0.05))
    valid, train_data = convos[:split], convos[split:]

    for name, data in [("train", train_data), ("valid", valid)]:
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for c in data:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")

    iters_per_epoch = max(1, len(train_data) // args.batch_size)
    total_iters     = iters_per_epoch * args.epochs

    lengths = [len(c["messages"]) for c in convos]
    print(f"Sessions   : {len(sessions):,}")
    print(f"Train      : {len(train_data):,}  |  Valid: {len(valid):,}")
    print(f"Turns/conv : min={min(lengths)} avg={sum(lengths)//len(lengths)} max={max(lengths)}")
    print(f"Iters      : {iters_per_epoch} × {args.epochs} epochs = {total_iters}\n")

    # Step 3 — Train
    print("── Step 3: Train ─────────────────────────")
    print(f"Model  : {MODEL_ID}")
    print(f"LR: {args.lr}  |  LoRA layers: {args.lora_layers}  |  Batch: {args.batch_size}  |  MaxSeq: {args.max_seq_len}\n")

    ok = train(args.data_dir, args.adapter_path, total_iters,
               args.lr, args.lora_layers, args.batch_size, args.max_seq_len)

    if ok:
        print(f"\nDone! Adapters saved to: {args.adapter_path}")
        print("Chat: python mlx/chat.py")
    else:
        print("\nTraining failed.")
        sys.exit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Fine-tune Qwen3.5-0.8B on WhatsApp data (Apple Silicon / MLX)")
    p.add_argument("--name",          default=YOUR_NAME,     help="Your name in WhatsApp")
    p.add_argument("--raw_dir",       default=RAW_DIR)
    p.add_argument("--data_dir",      default=DATA_DIR)
    p.add_argument("--adapter_path",  default=ADAPTER_PATH)
    p.add_argument("--gap_hours",     default=GAP_HOURS,     type=float)
    p.add_argument("--min_chars",     default=MIN_CHARS,     type=int)
    p.add_argument("--max_msg_chars", default=MAX_MSG_CHARS, type=int)
    p.add_argument("--max_turns",     default=MAX_TURNS,     type=int)
    p.add_argument("--epochs",        default=EPOCHS,        type=int)
    p.add_argument("--lr",            default=LEARNING_RATE, type=float)
    p.add_argument("--lora_layers",   default=LORA_LAYERS,   type=int)
    p.add_argument("--batch_size",    default=BATCH_SIZE,    type=int)
    p.add_argument("--max_seq_len",   default=MAX_SEQ_LEN,   type=int)
    p.add_argument("--skip-parse",    action="store_true",   help="Skip parsing, use existing parsed.jsonl")
    main(p.parse_args())
