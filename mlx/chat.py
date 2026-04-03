from mlx_lm import load, generate
from pathlib import Path

MODEL_ID     = "mlx-community/Qwen3.5-0.8B-MLX-4bit"
ADAPTER_PATH = "../checkpoints/adapters"

adapter = ADAPTER_PATH if Path(ADAPTER_PATH).exists() else None

print("Loading model...")
model, tokenizer = load(MODEL_ID, adapter_path=adapter)

if adapter:
    print("Using your fine-tuned model.")
else:
    print("No adapter found — using base Qwen3.5-0.8B.")

history = []

print("\nType 'quit' to exit, 'clear' to reset conversation.\n")

while True:
    try:
        user_input = input("You: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nBye!")
        break

    if not user_input:
        continue
    if user_input.lower() == "quit":
        print("Bye!")
        break
    if user_input.lower() == "clear":
        history = []
        print("Conversation cleared.\n")
        continue

    history.append({"role": "user", "content": user_input})

    prompt = tokenizer.apply_chat_template(
        history,
        tokenize=False,
        add_generation_prompt=True,
    )

    reply = generate(model, tokenizer, prompt=prompt, max_tokens=200, temp=0.8, top_p=0.9, verbose=False)

    print(f"Model: {reply}\n")
    history.append({"role": "assistant", "content": reply})
