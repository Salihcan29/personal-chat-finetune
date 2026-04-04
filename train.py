"""
Fine-tune with Unsloth (matches the working notebook).

Prerequisites: ``python prepare_dataset.py`` then this file.

Reads ``config.TRAIN_JSONL``, wipes that file on disk after loading (same as notebook),
saves LoRA + tokenizer to ``config.ADAPTER_DIR``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import unsloth  # noqa: F401 — before transformers
from datasets import Dataset
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only

import config


def _print_gpu_info() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this training script.")
    print(f"GPU  : {torch.cuda.get_device_name(0)}")
    print(f"VRAM : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"BF16 : {torch.cuda.is_bf16_supported()}")


def _load_training_rows(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run prepare_dataset.py first.")
    with path.open(encoding="utf-8") as f:
        raw = [json.loads(line) for line in f]
    path.write_text("", encoding="utf-8")
    print(f"Wiped {path} on disk (data only in memory now).")
    return raw


def run() -> None:
    _print_gpu_info()

    print("Loading model…")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config.MODEL_ID,
        max_seq_length=config.MAX_SEQ_LEN_TRAIN,
        load_in_4bit=False,
        load_in_16bit=True,
    )
    print("Model loaded.")

    model = FastLanguageModel.get_peft_model(
        model,
        r=config.LORA_R,
        lora_alpha=config.LORA_R,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
        max_seq_length=config.MAX_SEQ_LEN_TRAIN,
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    raw = _load_training_rows(config.TRAIN_JSONL)
    dataset = Dataset.from_list(
        [
            {
                "text": tokenizer.apply_chat_template(
                    r["messages"],
                    tokenize=False,
                    add_generation_prompt=False,
                )
            }
            for r in raw
        ]
    )
    print(f"Loaded {len(dataset):,} conversations.")

    steps_per_epoch = max(1, len(dataset) // (config.BATCH_SIZE * config.GRAD_ACCUM))
    total_steps = steps_per_epoch * config.EPOCHS
    print(f"{config.EPOCHS} epochs → {total_steps} optimizer steps")

    config.TRAINER_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=SFTConfig(
            dataset_text_field="text",
            max_seq_length=config.MAX_SEQ_LEN_TRAIN,
            per_device_train_batch_size=config.BATCH_SIZE,
            gradient_accumulation_steps=config.GRAD_ACCUM,
            max_steps=total_steps,
            learning_rate=config.LR,
            lr_scheduler_type="cosine",
            warmup_steps=50,
            optim="adamw_8bit",
            bf16=True,
            fp16=False,
            logging_steps=10,
            output_dir=str(config.TRAINER_OUTPUT_DIR),
            seed=42,
            report_to="none",
        ),
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )
    stats = trainer.train()
    m = stats.metrics
    rt = m.get("train_runtime", 0.0)
    loss = m.get("train_loss", float("nan"))
    print(f"Done! {rt:.0f}s | loss: {loss:.4f}")

    config.ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(config.ADAPTER_DIR))
    tokenizer.save_pretrained(str(config.ADAPTER_DIR))
    print(f"Saved adapter + tokenizer → {config.ADAPTER_DIR}/")


if __name__ == "__main__":
    run()
