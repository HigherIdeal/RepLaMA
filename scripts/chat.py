import argparse
import os
import sys
from pathlib import Path
from typing import List


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.tokenizer import Dialog
from model.generation import Llama


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Llama-3.2-1B-Instruct chat script")
    parser.add_argument(
        "--ckpt-dir",
        default="/home/iclab/.llama/checkpoints/Llama3.2-1B-Instruct",
        help="checkpoint directory",
    )
    parser.add_argument(
        "--tokenizer-path",
        default=None,
        help="tokenizer.model path (default: <ckpt-dir>/tokenizer.model)",
    )
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--max-batch-size", type=int, default=1)
    parser.add_argument("--max-gen-len", type=int, default=512)
    parser.add_argument("--system", default="", help="optional system prompt")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")

    tokenizer_path = args.tokenizer_path or str(Path(args.ckpt_dir) / "tokenizer.model")

    generator = Llama.build(
        ckpt_dir=args.ckpt_dir,
        tokenizer_path=tokenizer_path,
        max_seq_len=args.max_seq_len,
        max_batch_size=args.max_batch_size,
    )

    dialog: List[Dialog] = [[]]
    if args.system.strip():
        dialog[0].append({"role": "system", "content": args.system.strip()})

    print("Interactive chat started. Type /exit to quit.")
    while True:
        user_input = input("User> ").strip()
        if not user_input:
            continue
        if user_input in {"/exit", "/quit"}:
            break

        dialog[0].append({"role": "user", "content": user_input})
        result = generator.chat_completion(
            dialogs=dialog,
            max_gen_len=args.max_gen_len,
            temperature=args.temperature,
            top_p=args.top_p,
        )[0]
        answer = result["generation"]["content"]
        print(f"Assistant> {answer}\n")
        dialog[0].append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
