import argparse
import json
import os
import sys
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from unsloth import FastModel
from trl import SFTTrainer, SFTConfig
from datasets import Dataset
from unsloth.chat_templates import train_on_responses_only

MODEL_ID = "Qwen/Qwen3.5-0.8B"


def load_dataset(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def main(args):
    model, processor = FastModel.from_pretrained(
        model_name=MODEL_ID,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
    )
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor

    model = FastModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_r,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        random_state=42,
    )

    raw = load_dataset(args.dataset)
    formatted = [{"text": tokenizer.apply_chat_template(
        r["messages"], tokenize=False, add_generation_prompt=False, enable_thinking=False
    )} for r in raw]
    dataset = Dataset.from_list(formatted)

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=SFTConfig(
            dataset_text_field="text",
            max_seq_length=args.max_seq_length,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            warmup_steps=50,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            optim="adamw_8bit",
            weight_decay=0.01,
            max_grad_norm=0.3,
            bf16=True,
            logging_steps=10,
            save_steps=200,
            save_total_limit=2,
            output_dir=args.output_dir,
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

    final_dir = Path(args.output_dir) / "final"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"\nModel saved to {final_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",        default="../data/processed/train.jsonl")
    p.add_argument("--output_dir",     default="../checkpoints")
    p.add_argument("--epochs",         type=int,   default=3)
    p.add_argument("--lr",             type=float, default=2e-4)
    p.add_argument("--lora_r",         type=int,   default=16)
    p.add_argument("--batch_size",     type=int,   default=1)
    p.add_argument("--grad_accum",     type=int,   default=4)
    p.add_argument("--max_seq_length", type=int,   default=2048)
    main(p.parse_args())
