import argparse
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.generation import Llama

FIXED_SEED = 99
TOKEN_CACHE_PATH = ROOT / ".cache" / "wikitext2_test_tokens.pt"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Perplexity evaluation on WikiText-2")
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
    parser.add_argument("--seq-len", type=int, default=2048, help="evaluation sequence length")
    parser.add_argument("--samples", type=int, default=128, help="number of sampled sequences")
    return parser


def set_dist_env() -> None:
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")


def load_wikitext2_test_text() -> tuple[str, float, float]:
    load_t0 = time.perf_counter()
    dataset = load_dataset(
        "wikitext",
        "wikitext-2-raw-v1",
        split="test",
    )
    dataset_load_sec = time.perf_counter() - load_t0

    prep_t0 = time.perf_counter()
    texts = [x for x in dataset["text"] if x.strip()]
    text = "\n\n".join(texts)
    prep_sec = time.perf_counter() - prep_t0
    return text, dataset_load_sec, prep_sec


def load_or_build_token_cache(llama: Llama) -> tuple[list[int], dict[str, float | bool]]:
    if TOKEN_CACHE_PATH.exists():
        cache_t0 = time.perf_counter()
        payload = torch.load(TOKEN_CACHE_PATH, map_location="cpu")
        cache_load_sec = time.perf_counter() - cache_t0
        return payload["token_ids"], {"cache_hit": True, "cache_load_sec": cache_load_sec}

    print("Token cache not found. Building cache from WikiText-2...")
    loading_to_tokenized_t0 = time.perf_counter()
    text, dataset_load_sec, text_prep_sec = load_wikitext2_test_text()
    tokenize_t0 = time.perf_counter()
    token_ids = llama.tokenizer.encode(text, bos=True, eos=True)
    tokenize_sec = time.perf_counter() - tokenize_t0
    loading_to_tokenized_sec = time.perf_counter() - loading_to_tokenized_t0

    TOKEN_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_t0 = time.perf_counter()
    torch.save({"token_ids": token_ids}, TOKEN_CACHE_PATH)
    cache_save_sec = time.perf_counter() - save_t0

    stats = {
        "cache_hit": False,
        "loading_to_tokenized_sec": loading_to_tokenized_sec,
        "dataset_load_sec": dataset_load_sec,
        "text_prep_sec": text_prep_sec,
        "tokenize_sec": tokenize_sec,
        "cache_save_sec": cache_save_sec,
    }
    return token_ids, stats


@torch.inference_mode()
def compute_ppl(llama: Llama, token_ids: list[int], seq_len: int, samples: int, seed: int = FIXED_SEED) -> float:
    if len(token_ids) < seq_len + 1:
        raise ValueError(
            f"Tokenized corpus is too short: {len(token_ids)} < seq_len+1 ({seq_len + 1})."
        )

    max_start = len(token_ids) - (seq_len + 1)
    all_starts = list(range(max_start + 1))
    rng = random.Random(seed)
    if samples >= len(all_starts):
        starts = all_starts
    else:
        starts = rng.sample(all_starts, k=samples)

    total_nll = 0.0
    total_tokens = 0
    total_forward_time_sec = 0.0

    model = llama.model
    model.eval()

    progress = tqdm(starts, desc="Evaluating", unit="sample")
    for start in progress:
        window = token_ids[start : start + seq_len + 1]
        tokens = torch.tensor(window[:-1], dtype=torch.long, device="cuda").unsqueeze(0)
        targets = torch.tensor(window[1:], dtype=torch.long, device="cuda").unsqueeze(0)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits = model.forward(tokens, start_pos=0)
        torch.cuda.synchronize()
        total_forward_time_sec += time.perf_counter() - t0
        loss = F.cross_entropy(
            input=logits.transpose(1, 2),
            target=targets,
            reduction="sum",
        )
        total_nll += float(loss.item())
        total_tokens += targets.numel()
        avg_nll = total_nll / total_tokens
        progress.set_postfix(running_ppl=f"{math.exp(avg_nll):.6f}")

    avg_nll = total_nll / total_tokens
    ppl = math.exp(avg_nll)
    avg_forward_time_sec = total_forward_time_sec / len(starts)
    return ppl, avg_forward_time_sec, total_forward_time_sec


def main() -> None:
    args = build_parser().parse_args()
    set_dist_env()

    tokenizer_path = args.tokenizer_path or str(Path(args.ckpt_dir) / "tokenizer.model")
    llama = Llama.build(
        ckpt_dir=args.ckpt_dir,
        tokenizer_path=tokenizer_path,
        max_seq_len=args.seq_len,
        max_batch_size=1,
    )

    token_ids, token_stats = load_or_build_token_cache(llama)
    print(f"Tokenized test corpus length: {len(token_ids)}")
    if token_stats["cache_hit"]:
        print(f"Token cache hit: {TOKEN_CACHE_PATH}")
        print(f"Token cache load time: {token_stats['cache_load_sec']:.3f} s")
    else:
        print(f"Token cache saved: {TOKEN_CACHE_PATH}")
        print(f"Load+tokenize elapsed: {token_stats['loading_to_tokenized_sec']:.3f} s")
        print(f"Dataset load time: {token_stats['dataset_load_sec']:.3f} s")
        print(f"Text prep time: {token_stats['text_prep_sec']:.3f} s")
        print(f"Tokenize time: {token_stats['tokenize_sec']:.3f} s")
        print(f"Token cache save time: {token_stats['cache_save_sec']:.3f} s")
    print(f"Evaluating with seq_len={args.seq_len}, samples={args.samples}")

    ppl, avg_forward_time_sec, total_forward_time_sec = compute_ppl(
        llama=llama,
        token_ids=token_ids,
        seq_len=args.seq_len,
        samples=args.samples,
        seed=FIXED_SEED,
    )

    print()
    print("=== Final Result ===")
    print(f"Dataset : wikitext-2-raw-v1 (test)")
    print(f"Seq len : {args.seq_len}")
    print(f"Samples : {args.samples}")
    print(f"PPL     : {ppl:.6f}")
    print(f"Avg fwd : {avg_forward_time_sec * 1000.0:.3f} ms/sample")
    print(f"Sum fwd : {total_forward_time_sec:.3f} s")


if __name__ == "__main__":
    main()
