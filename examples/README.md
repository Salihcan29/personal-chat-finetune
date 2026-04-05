# WhatsApp exports for this project

The training pipeline reads plain-text exports from WhatsApp. Full instructions below.

## Export a chat (phone)

Steps are the same on **iPhone** and **Android**; labels may vary slightly by app version.

1. Open **WhatsApp** on your phone.
2. Open the **chat** you want (one person or a group).
3. Tap the **chat title** at the top (contact name or group name).
4. Scroll down and tap **Export chat** (or **More** → **Export chat** on some versions).
5. Choose **Without media** — you only need text. Media makes huge files and is not used here.
6. Share or save the file (AirDrop, Files, email to yourself, etc.) and get a **`.zip`** or **`.txt`** on your computer.
7. If you get a **zip**, unzip it. You should end up with a **`.txt`** file whose name looks like `WhatsApp Chat with Someone.txt`.

Repeat for **each chat** you want to include (see [Multiple chats](#multiple-chats)).

## Put files where the pipeline expects them

Copy every export **`.txt`** into the project’s **`data/raw/`** folder (create it if needed):

```text
data/raw/
  WhatsApp Chat with Alice.txt
  WhatsApp Chat with Bob.txt
  ...
```

The parser loads **all** `*.txt` files in that folder.

## Multiple chats (recommended)

One chat often does not contain enough of *your* messages for good fine-tuning. You can **combine several exports**:

- Export **2–5+** private chats (or groups you participate in) where you write regularly.
- Use the **same phone / WhatsApp account** so your display name is consistent.
- In **`config.py`**, set **`YOUR_NAME`** to match **exactly** how your name appears in the export (case-insensitive).

Each **`.txt` file is one WhatsApp chat**. Messages are sorted by time **inside that file only**; **sessions and training rows never mix two exports**, so talking to three people in parallel (three files) does not interleave unrelated threads into one conversation.

### Session boundaries (`GAP_MINUTES`, `MAX_SESSION_HOURS`)

A training “conversation” is built from a **session**: messages in time order until a split happens.

- **`GAP_MINUTES`** — if the **silence** between two consecutive messages is longer than this, a new session starts. Default is **5 minutes**.
- **`MAX_SESSION_HOURS`** — a session cannot span more than this **wall‑clock** time from first message to last, even when every gap stays under `GAP_MINUTES` (stops long ping‑pong threads).

Edit both in **`config.py`** if your `train.jsonl` rows still feel mixed.

### Chat labels in `config.py` (`PEER_NAME` / `ASSISTANT_NAME`)

Training turns everyone who is **not** you into a single **user** role and your lines into **assistant**. In **`chat.py`**, `PEER_NAME` and `ASSISTANT_NAME` are only the **prompt prefixes** in the terminal (defaults: Alice / Bob, like a generic two-person thread).

- **One export (one contact):** feel free to set them to that person’s name and yours — it matches how you think about the thread.
- **Several exports in `data/raw/`:** each file still produces its own sessions; `train.jsonl` is the union of all of them. Within **one** group chat file, everyone who is not you is still a single **user** role (the model does not separate “which friend” by name unless you change the pipeline). Custom `PEER_NAME` / `ASSISTANT_NAME` are only REPL labels.

## Checklist before `python prepare_dataset.py`

| Check | Why |
|--------|-----|
| Exports are **`.txt`** in `data/raw/` | The script only reads `*.txt` there |
| **`YOUR_NAME`** in `config.py` matches the export | Otherwise your messages are not labeled as “you” |
| **Without media** | Smaller files; parser is text-only |
| Enough total messages | If training examples are too few, relax `MIN_TURNS` in `config.py` or add more chats |

## Sample file in this folder

`WhatsApp Chat with Friend.txt` is a **tiny** fake-style sample for testing the parser only — replace it with your real exports under `data/raw/` for training.

## Privacy

Exports contain private messages. **`data/`** is gitignored — do not commit real exports or datasets to a public repository.
