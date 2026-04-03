import argparse
import subprocess
import sys
from pathlib import Path

MODEL_ID = "mlx-community/Qwen3.5-0.8B-MLX-4bit"


def train(data_dir, adapter_path, iters, lr, lora_layers, batch_size, max_seq_len):
    Path(adapter_path).mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "-m", "mlx_lm", "lora",
        "--model",           MODEL_ID,
        "--train",
        "--data",            data_dir,
        "--iters",           str(iters),
        "--batch-size",      str(batch_size),
        "--num-layers",      str(lora_layers),
        "--learning-rate",   str(lr),
        "--adapter-path",    adapter_path,
        "--max-seq-length",  str(max_seq_len),
        "--steps-per-eval",  "200",
        "--save-every",      "200",
        "--seed",            "42",
    ]

    print(f"Model  : {MODEL_ID}")
    print(f"Iters  : {iters}  |  LR: {lr}  |  Layers: {lora_layers}  |  Batch: {batch_size}  |  MaxSeq: {max_seq_len}")
    print()

    result = subprocess.run(cmd)
    return result.returncode == 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",     default="../data/processed")
    p.add_argument("--adapter_path", default="../checkpoints/adapters")
    p.add_argument("--iters",        type=int,   default=1000)
    p.add_argument("--lr",           type=float, default=2e-4)
    p.add_argument("--lora_layers",  type=int,   default=8)
    p.add_argument("--batch_size",   type=int,   default=1)
    p.add_argument("--max_seq_len",  type=int,   default=1024)
    args = p.parse_args()

    ok = train(args.data_dir, args.adapter_path, args.iters, args.lr,
               args.lora_layers, args.batch_size, args.max_seq_len)
    sys.exit(0 if ok else 1)
