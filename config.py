"""
Single place for paths and hyperparameters. Edit here — no CLI.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent

# --- WhatsApp → your display name as in exports (see examples/README.md) ---
YOUR_NAME = "salihcan"

# --- Data layout ---
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
# One JSONL per WhatsApp export (same basename as ``data/raw/*.txt``) — never one merged timeline.
PARSED_BY_CHAT_DIR = DATA_PROCESSED / "parsed_by_chat"
TRAIN_JSONL = DATA_PROCESSED / "train.jsonl"
VALID_JSONL = DATA_PROCESSED / "valid.jsonl"

# Session / turn filtering (used by scripts/build_dataset.py)
# Silence longer than this between two consecutive messages → new session.
GAP_MINUTES = 5
# Optional cap on wall-clock session length. ``None`` = only split on silence above.
# A numeric value starts a **new** session mid-thread when the span is exceeded, so
# those rows can look like they begin in the middle of a chat — avoid if you want
# only gap-based boundaries.
MAX_SESSION_HOURS = None
MIN_CHARS = 2
MAX_MSG_CHARS = 500
MIN_TURNS = 6
MAX_TURNS = 20

# --- Training (Unsloth + TRL) ---
MODEL_ID = "Qwen/Qwen3.5-2B"
ADAPTER_DIR = ROOT / "adapter"
EPOCHS = 6
BATCH_SIZE = 8
GRAD_ACCUM = 4
LR = 2e-4
LORA_R = 32
MAX_SEQ_LEN_TRAIN = 1024

# HF Trainer scratch (checkpoints during train — not the final LoRA save)
TRAINER_OUTPUT_DIR = ROOT / "outputs"

# --- Inference / chat (loads same folder training writes) ---
MAX_SEQ_LEN_INFERENCE = 4096

# REPL labels only (like "Alice:" / "Bob:"). See examples/README.md — naming matters
# for one-on-one exports; with multiple chats merged, these are cosmetic.
PEER_NAME = "Alice"
ASSISTANT_NAME = "Bob"

GEN_MAX_NEW_TOKENS = 300
GEN_TEMPERATURE = 0.7
GEN_TOP_P = 0.8
GEN_TOP_K = 20
GEN_REPETITION_PENALTY = 1.3
