# Data directory

| Folder | Contents |
|--------|----------|
| **`raw/`** | WhatsApp export `*.txt` files (you add these — not committed). |
| **`processed/`** | Generated `parsed_by_chat/*.jsonl`, `train.jsonl`, `valid.jsonl` from `prepare_dataset.py` (not committed). |

How to export chats from your phone → **`examples/README.md`**.

Then run **`python prepare_dataset.py`** from the repo root.

`data/raw/*.txt` is **gitignored** — Git never commits those files; they stay local. Only copy the repo to a public place without also copying your `data/` folder if you don’t want that machine to see the exports.
