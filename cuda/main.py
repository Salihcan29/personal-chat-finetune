"""
cuda/main.py — full pipeline for NVIDIA GPU (Unsloth + CUDA)

Steps:
    1. Parse WhatsApp exports
    2. Build training dataset
    3. Fine-tune with Unsloth LoRA

Usage:
    python cuda/main.py
    python cuda/main.py --name Ahmet --epochs 5 --skip-parse
"""

import argparse
import json
import os
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# ── Config ────────────────────────────────────────────────────────────────────

ROOT = Path(__file__).parent.parent  # project root, works regardless of cwd

YOUR_NAME     = "salihcan"
RAW_DIR       = str(ROOT / "data/raw")
DATA_DIR      = str(ROOT / "data/processed")
OUTPUT_DIR    = str(ROOT / "checkpoints")
MODEL_ID      = "Qwen/Qwen3.5-0.8B"

GAP_HOURS     = 1
MIN_CHARS     = 10
MAX_MSG_CHARS = 500
MAX_TURNS     = 30

EPOCHS        = 3
LEARNING_RATE = 2e-4
LORA_R        = 16
BATCH_SIZE    = 1
GRAD_ACCUM    = 4
MAX_SEQ_LEN   = 2048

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

def train(data_dir, output_dir, epochs, lr, lora_r, batch_size, grad_accum, max_seq_len):
    from unsloth import FastModel
    from trl import SFTTrainer, SFTConfig
    from datasets import Dataset
    from unsloth.chat_templates import train_on_responses_only

    model, processor = FastModel.from_pretrained(
        model_name=MODEL_ID,
        max_seq_length=max_seq_len,
        load_in_4bit=True,
    )
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor

    model = FastModel.get_peft_model(
        model,
        r=lora_r,
        lora_alpha=lora_r,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        random_state=42,
    )

    with open(f"{data_dir}/train.jsonl", encoding="utf-8") as f:
        raw = [json.loads(l) for l in f]

    formatted = [{"text": tokenizer.apply_chat_template(
        r["messages"], tokenize=False, add_generation_prompt=False, enable_thinking=False
    )} for r in raw]

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=Dataset.from_list(formatted),
        args=SFTConfig(
            dataset_text_field="text",
            max_seq_length=max_seq_len,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=grad_accum,
            num_train_epochs=epochs,
            warmup_steps=50,
            learning_rate=lr,
            lr_scheduler_type="cosine",
            optim="adamw_8bit",
            weight_decay=0.01,
            max_grad_norm=0.3,
            bf16=True,
            logging_steps=10,
            save_steps=200,
            save_total_limit=2,
            output_dir=output_dir,
            seed=42,
            report_to="none",
        ),
    )

    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    trainer.train()

    final_dir = Path(output_dir) / "final"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"\nModel saved to {final_dir}")

# ── Main ──────────────────────────────────────────────────────────────────────

def main(args):
    out = Path(args.data_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Step 1 — Parse
    if not args.skip_parse:
        print("── Step 1: Parse ─────────────────────────")
        messages = parse_all(args.raw_dir, args.name)
        with open(out / "parsed.jsonl", "w", encoding="utf-8") as f:
            for m in messages:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        mine = sum(1 for m in messages if m["is_me"])
        print(f"Total: {len(messages):,}  |  Yours: {mine:,}\n")
    else:
        print("── Step 1: Parse (skipped) ───────────────")
        with open(out / "parsed.jsonl", encoding="utf-8") as f:
            messages = [json.loads(l) for l in f]
        print(f"Loaded {len(messages):,} messages\n")

    # Step 2 — Build dataset
    print("── Step 2: Build dataset ─────────────────")
    sessions = split_into_sessions(messages, args.gap_hours)
    convos   = build_conversations(sessions, args.min_chars, args.max_msg_chars, args.max_turns)

    random.seed(42)
    random.shuffle(convos)
    split             = max(1, int(len(convos) * 0.05))
    valid, train_data = convos[:split], convos[split:]

    for name, data in [("train", train_data), ("valid", valid)]:
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for c in data:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")

    lengths = [len(c["messages"]) for c in convos]
    print(f"Sessions : {len(sessions):,}")
    print(f"Train    : {len(train_data):,}  |  Valid: {len(valid):,}")
    print(f"Turns    : min={min(lengths)} avg={sum(lengths)//len(lengths)} max={max(lengths)}\n")

    # Step 3 — Train
    print("── Step 3: Train ─────────────────────────")
    print(f"Model    : {MODEL_ID}")
    print(f"Epochs   : {args.epochs}  |  LR: {args.lr}  |  LoRA r: {args.lora_r}  |  Batch: {args.batch_size}×{args.grad_accum}\n")

    train(args.data_dir, args.output_dir, args.epochs, args.lr,
          args.lora_r, args.batch_size, args.grad_accum, args.max_seq_len)

    print("\nDone! Chat: python cuda/chat.py")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Fine-tune Qwen3.5-0.8B on WhatsApp data (NVIDIA / Unsloth)")
    p.add_argument("--name",          default=YOUR_NAME)
    p.add_argument("--raw_dir",       default=RAW_DIR)
    p.add_argument("--data_dir",      default=DATA_DIR)
    p.add_argument("--output_dir",    default=OUTPUT_DIR)
    p.add_argument("--gap_hours",     default=GAP_HOURS,     type=float)
    p.add_argument("--min_chars",     default=MIN_CHARS,     type=int)
    p.add_argument("--max_msg_chars", default=MAX_MSG_CHARS, type=int)
    p.add_argument("--max_turns",     default=MAX_TURNS,     type=int)
    p.add_argument("--epochs",        default=EPOCHS,        type=int)
    p.add_argument("--lr",            default=LEARNING_RATE, type=float)
    p.add_argument("--lora_r",        default=LORA_R,        type=int)
    p.add_argument("--batch_size",    default=BATCH_SIZE,    type=int)
    p.add_argument("--grad_accum",    default=GRAD_ACCUM,    type=int)
    p.add_argument("--max_seq_len",   default=MAX_SEQ_LEN,   type=int)
    p.add_argument("--skip-parse",    action="store_true")
    main(p.parse_args())
