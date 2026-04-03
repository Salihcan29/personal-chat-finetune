# Personal Chat Fine-tune

I built this to answer a simple question: *what if I fine-tuned an LLM on my own messages?*

Using WhatsApp's built-in export feature, I trained a small language model on my real conversations to see how well it could learn my writing style. If you're curious, you can try the same thing with your own chats — the pipeline handles everything from raw export to a working model.

I'm still running experiments. If the results are good, I plan to develop this further and share my findings here.

Supports two backends depending on your hardware:

| Backend | Hardware | File |
|---|---|---|
| **MLX** | Apple Silicon (M1/M2/M3/M4) | `mlx/main.py` |
| **Unsloth + CUDA** | NVIDIA GPU / Google Colab | `cuda/main.py` |

---

## How It Works

```
WhatsApp .txt export
        │
        ▼
  1. Parse messages          Extract sender, timestamp, text
        │
        ▼
  2. Build conversations     Group by time gap (≥1h = new session)
        │                    Merge consecutive same-sender messages
        ▼                    Drop spam / pastes (>500 chars)
  3. Fine-tune (LoRA)        Train only on your replies
        │
        ▼
  chat.py                    Chat with the result
```

Real conversation sessions are detected by time gaps — not artificial Q&A slicing. Each training example is a full conversation from the start.

---

## Quick Start

### Apple Silicon (MLX)

```bash
conda env create -f mlx/environment.yml
conda activate chat-finetune-mlx

# Put your WhatsApp .txt exports in data/raw/, then:
python mlx/main.py --name "yourname"

# Chat:
python mlx/chat.py
```

### NVIDIA GPU / Google Colab

```bash
conda env create -f cuda/environment.yml
conda activate chat-finetune-cuda

python cuda/main.py --name "yourname"

# Chat:
python cuda/chat.py
```

### Google Colab (free T4)

1. Upload `cuda/main.py` and your `train.jsonl` to Colab
2. Install deps: `!pip install unsloth trl transformers datasets peft accelerate`
3. Run: `!python main.py --skip-parse`

---

## Exporting WhatsApp Chats

1. Open WhatsApp on your phone
2. Open a chat → tap the contact name → **Export Chat** → **Without Media**
3. Place the `.txt` file(s) in `data/raw/`

The parser handles both iOS and Android export formats automatically.

---

## Options

Both `mlx/main.py` and `cuda/main.py` accept the same arguments:

```
--name          Your name exactly as it appears in WhatsApp  [required]
--epochs        Training epochs                              [default: 3]
--gap_hours     Hours of silence that marks a new session    [default: 1]
--min_chars     Drop messages shorter than N chars           [default: 10]
--max_msg_chars Drop messages longer than N chars            [default: 500]
--max_turns     Cap sessions at N turns (from beginning)     [default: 30]
--skip-parse    Skip parsing, reuse existing parsed.jsonl
```

---

## Project Structure

```
├── mlx/
│   ├── main.py          Full pipeline (parse → dataset → train)
│   ├── train.py         MLX LoRA training
│   ├── chat.py          Terminal chat (auto-loads adapter if present)
│   ├── environment.yml
│   └── requirements.txt
│
├── cuda/
│   ├── main.py          Full pipeline (parse → dataset → train)
│   ├── train.py         Unsloth LoRA training
│   ├── chat.py          Terminal chat
│   ├── environment.yml
│   └── requirements.txt
│
├── scripts/
│   ├── parse_whatsapp.py   Standalone parser (CLI)
│   └── build_dataset.py    Standalone dataset builder (CLI)
│
├── examples/
│   └── WhatsApp Chat with Friend.txt   Sample export for testing
│
├── data/                ← gitignored (your personal messages go here)
└── checkpoints/         ← gitignored (trained adapters saved here)
```

---

## Models

| Backend | Model | Size | VRAM |
|---|---|---|---|
| MLX | `mlx-community/Qwen3.5-0.8B-MLX-4bit` | 0.8B (4-bit) | ~2 GB |
| CUDA | `Qwen/Qwen3.5-0.8B` | 0.8B (4-bit via Unsloth) | ~3 GB |

Training time (3 epochs, ~2,800 conversations):

| Hardware | Time |
|---|---|
| M2 Pro 16GB | ~18 hours |
| T4 (Colab/Kaggle) | ~1.5–2.5 hours |
| RTX 3090 | ~30–45 min |

---

## Privacy

- Your chat data **never leaves your machine** unless you explicitly upload it to Colab/Kaggle
- `data/` and `checkpoints/` are gitignored — raw messages and trained weights are never committed
- If using Colab/Kaggle: upload only `train.jsonl` (processed pairs), not raw chat exports; delete it after training
