from pathlib import Path

MODEL_DIR = "../checkpoints/final"

if not Path(MODEL_DIR).exists():
    print(f"No trained model found at {MODEL_DIR}")
    print("Run main.py first to train.")
    exit(1)

from unsloth import FastModel

print("Loading model...")
model, processor = FastModel.from_pretrained(MODEL_DIR)
tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
FastModel.for_inference(model)

print("Model loaded.")
print("\nType 'quit' to exit, 'clear' to reset conversation.\n")

history = []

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

    inputs = tokenizer.apply_chat_template(
        history,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
    ).to(model.device)

    outputs = model.generate(
        input_ids=inputs,
        max_new_tokens=200,
        temperature=0.8,
        top_p=0.9,
        do_sample=True,
    )

    reply = tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True)
    print(f"Model: {reply}\n")
    history.append({"role": "assistant", "content": reply})
