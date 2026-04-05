# Personal chat fine-tune (Unsloth)

WhatsApp export → JSONL → LoRA in **`adapter/`** → **`chat.py`**.

## Setup

Install **PyTorch with CUDA**, then:

```bash
pip install -r requirements.txt
```

Edit **`config.py`** (`YOUR_NAME`, `PEER_NAME`, paths, hyperparameters).

**Exporting chats from your phone:** step-by-step (including **multiple chats**) → see **`examples/README.md`**.

## Pipeline

1. Put one or more WhatsApp **`*.txt`** exports in **`data/raw/`** (see `examples/README.md`). Each file is one chat; sessions and parsed output stay **per file** (no global time merge across chats).
2. **`python prepare_dataset.py`** — writes `data/processed/parsed_by_chat/<chat>.jsonl`, `train.jsonl`, `valid.jsonl`.
3. **`python train.py`** — reads `data/processed/train.jsonl`, **wipes that file after loading**, trains, saves to **`adapter/`**.
4. **`python chat.py`** — loads **`adapter/`** and runs the REPL.

## Layout

| Path | Role |
|------|------|
| `config.py` | All settings (no CLI) |
| `prepare_dataset.py` | Parse + build dataset |
| `train.py` | Unsloth LoRA training |
| `chat.py` | Inference |
| `scripts/parse_whatsapp.py` | Parse exports |
| `scripts/build_dataset.py` | Sessions → conversations |

## Privacy

The **`data/`** tree (README + empty `raw/` / `processed/`) is in git; your **`.txt` exports and `.jsonl` files** are not (see `.gitignore`). **`adapter/`** and trained weights stay gitignored.
