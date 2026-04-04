"""
Load ``adapter/`` and chat (same pattern as the Inference notebook).

  python chat.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import unsloth  # noqa: F401
from unsloth import FastLanguageModel

import config


def _generation_kwargs(tokenizer):
    return dict(
        max_new_tokens=config.GEN_MAX_NEW_TOKENS,
        temperature=config.GEN_TEMPERATURE,
        top_p=config.GEN_TOP_P,
        top_k=config.GEN_TOP_K,
        do_sample=True,
        repetition_penalty=config.GEN_REPETITION_PENALTY,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )


def run() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required to load and run this model.")

    ap = config.ADAPTER_DIR
    if not (ap / "adapter_config.json").is_file():
        raise FileNotFoundError(f"No adapter at {ap}. Train with train.py first.")

    print("Loading adapter…")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(ap),
        max_seq_length=config.MAX_SEQ_LEN_INFERENCE,
        load_in_4bit=False,
        load_in_16bit=True,
    )
    FastLanguageModel.for_inference(model)
    print("Ready. Type quit / q / exit to stop.\n")

    gen_kw = _generation_kwargs(tokenizer)
    history: list[dict[str, str]] = []
    prompt = f"{config.PEER_NAME}: "

    while True:
        try:
            user_input = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if user_input.lower() in ("quit", "exit", "q"):
            break
        if not user_input:
            continue

        history.append({"role": "user", "content": user_input})
        text = tokenizer.apply_chat_template(
            history,
            add_generation_prompt=True,
            tokenize=False,
        )
        inputs = tokenizer(
            text=text,
            return_tensors="pt",
            add_special_tokens=False,
        ).to(model.device)

        outputs = model.generate(**inputs, **gen_kw)
        reply = (
            tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1] :],
                skip_special_tokens=True,
            )
            .strip()
        )

        for line in reply.split("\n"):
            print(f"{config.ASSISTANT_NAME}: {line}")
        print()

        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    run()
