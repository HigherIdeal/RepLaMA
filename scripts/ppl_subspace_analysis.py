import argparse
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from datasets import load_dataset
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.generation import Llama
import model.model as model_impl


FIXED_SEED = 99
TOKEN_CACHE_PATH = ROOT / ".cache" / "wikitext2_test_tokens.pt"
DEFAULT_INPUT_REPORT_PATH = ROOT / "reports" / "analysis_input.md"
DEFAULT_OUTPUT_REPORT_PATH = ROOT / "reports" / "analysis_output.md"

INPUT_SITE_ORDER = [
    "attn_qkv_in",
    "attn_o_in",
    "ffn_w1w3_in",
    "ffn_w2_in",
]
OUTPUT_SITE_ORDER = [
    "q_out",
    "k_out",
    "v_out",
    "o_out",
    "w1_out",
    "w3_out",
    "w2_out",
]

INPUT_SITE_GROUPS = [
    ("input", INPUT_SITE_ORDER),
]
OUTPUT_SITE_GROUPS = [
    ("output_attn", ["q_out", "k_out", "v_out", "o_out", "w2_out"]),
    ("output_w1", ["w1_out"]),
    ("output_w3", ["w3_out"]),
]


@dataclass
class SubspaceResult:
    key: str
    layer: int
    site: str
    feature_dim: int
    vectors_seen: int
    vectors_used: int
    value_mean: float
    value_std: float
    norm_mean: float
    norm_std: float
    k90: int
    k95: int
    k99: int
    participation_ratio: float
    top1_ratio: float
    top5_ratio: float
    top10_ratio: float


class ExactCovCollector:
    def __init__(self):
        self.feature_dim = 0
        self.vectors_seen = 0
        self.vectors_used = 0
        self.element_count = 0
        self.sum_vec: torch.Tensor | None = None
        self.xtx: torch.Tensor | None = None
        self.sum_elements = 0.0
        self.sumsq_elements = 0.0
        self.sum_norm = 0.0
        self.sumsq_norm = 0.0

    def update(self, x: torch.Tensor) -> None:
        flat = x.detach().reshape(-1, x.shape[-1]).double().cpu()
        n, d = flat.shape
        self.feature_dim = d
        self.vectors_seen += n
        self.vectors_used += n
        self.element_count += n * d

        if self.sum_vec is None:
            self.sum_vec = torch.zeros(d, dtype=torch.float64)
        self.sum_vec += flat.sum(dim=0)

        if self.xtx is None:
            self.xtx = torch.zeros((d, d), dtype=torch.float64)
        self.xtx += flat.t().matmul(flat)

        self.sum_elements += float(flat.sum().item())
        self.sumsq_elements += float(flat.square().sum().item())

        norms = torch.linalg.vector_norm(flat, dim=1)
        self.sum_norm += float(norms.sum().item())
        self.sumsq_norm += float(norms.square().sum().item())

    def finalize(self, key: str, layer: int, site: str) -> SubspaceResult:
        if self.vectors_seen < 2 or self.sum_vec is None or self.xtx is None:
            raise RuntimeError(f"Insufficient vectors for {key}.")

        n = self.vectors_seen
        mean_vec = self.sum_vec / n
        cov = self.xtx / n - torch.outer(mean_vec, mean_vec)
        cov = (cov + cov.t()) * 0.5

        eigvals = torch.linalg.eigvalsh(cov)
        eigvals = torch.clamp(eigvals, min=0.0)
        eigvals = torch.flip(eigvals, dims=[0])

        total = float(eigvals.sum().item())
        if total <= 0:
            raise RuntimeError(f"Zero total variance for {key}.")

        ratios = eigvals / total
        csum = torch.cumsum(ratios, dim=0)

        def k_for(thresh: float) -> int:
            hit = torch.nonzero(csum >= thresh, as_tuple=False)
            return int(hit[0].item() + 1) if hit.numel() > 0 else int(csum.shape[0])

        value_mean = self.sum_elements / max(self.element_count, 1)
        ex2 = self.sumsq_elements / max(self.element_count, 1)
        value_std = math.sqrt(max(0.0, ex2 - value_mean * value_mean))

        norm_mean = self.sum_norm / max(n, 1)
        en2 = self.sumsq_norm / max(n, 1)
        norm_std = math.sqrt(max(0.0, en2 - norm_mean * norm_mean))

        return SubspaceResult(
            key=key,
            layer=layer,
            site=site,
            feature_dim=self.feature_dim,
            vectors_seen=self.vectors_seen,
            vectors_used=self.vectors_used,
            value_mean=value_mean,
            value_std=value_std,
            norm_mean=norm_mean,
            norm_std=norm_std,
            k90=k_for(0.90),
            k95=k_for(0.95),
            k99=k_for(0.99),
            participation_ratio=float((eigvals.sum().pow(2) / (eigvals.pow(2).sum() + 1e-12)).item()),
            top1_ratio=float(ratios[:1].sum().item()),
            top5_ratio=float(ratios[:5].sum().item()),
            top10_ratio=float(ratios[:10].sum().item()),
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Exact streaming subspace analysis for layer inputs/outputs")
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
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--input-report-path", type=str, default=str(DEFAULT_INPUT_REPORT_PATH))
    parser.add_argument("--output-report-path", type=str, default=str(DEFAULT_OUTPUT_REPORT_PATH))
    parser.add_argument(
        "--layer-start",
        type=int,
        default=0,
        help="start layer index (inclusive) for analysis range.",
    )
    parser.add_argument(
        "--layer-end",
        type=int,
        default=-1,
        help="end layer index (inclusive). -1 means last layer.",
    )
    return parser


def set_dist_env() -> None:
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")


def load_wikitext2_test_text() -> str:
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    texts = [x for x in dataset["text"] if x.strip()]
    return "\n\n".join(texts)


def load_or_build_token_cache(llama: Llama) -> Tuple[List[int], Dict[str, float | bool]]:
    if TOKEN_CACHE_PATH.exists():
        t0 = time.perf_counter()
        payload = torch.load(TOKEN_CACHE_PATH, map_location="cpu")
        return payload["token_ids"], {"cache_hit": True, "cache_load_sec": time.perf_counter() - t0}

    t0 = time.perf_counter()
    text = load_wikitext2_test_text()
    tokenize_t0 = time.perf_counter()
    token_ids = llama.tokenizer.encode(text, bos=True, eos=True)
    tokenize_sec = time.perf_counter() - tokenize_t0
    elapsed = time.perf_counter() - t0

    TOKEN_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"token_ids": token_ids}, TOKEN_CACHE_PATH)
    return token_ids, {
        "cache_hit": False,
        "load_plus_tokenize_sec": elapsed,
        "tokenize_sec": tokenize_sec,
    }


def get_sample_starts(token_ids: List[int], seq_len: int, samples: int, seed: int) -> List[int]:
    if len(token_ids) < seq_len + 1:
        raise ValueError(f"Tokenized corpus too short: {len(token_ids)} < {seq_len + 1}.")
    max_start = len(token_ids) - (seq_len + 1)
    all_starts = list(range(max_start + 1))
    rng = random.Random(seed)
    if samples >= len(all_starts):
        return all_starts
    return rng.sample(all_starts, k=samples)


def make_collectors(site_names: Sequence[str]) -> Dict[str, ExactCovCollector]:
    return {site: ExactCovCollector() for site in site_names}


def run_layer_collection_group(
    starts: List[int],
    seq_len: int,
    token_ids: List[int],
    llama: Llama,
    layer_idx: int,
    group_name: str,
    collectors: Dict[str, ExactCovCollector],
) -> None:
    target_sites = set(collectors.keys())

    def analysis_hook(hook_layer_idx: int, site: str, tensor: torch.Tensor) -> None:
        if hook_layer_idx == layer_idx and site in target_sites:
            collectors[site].update(tensor)

    model_impl.set_analysis_hook(analysis_hook)
    try:
        with torch.inference_mode():
            progress = tqdm(starts, desc=f"layer{layer_idx}:{group_name}", unit="sample")
            for start in progress:
                window = token_ids[start : start + seq_len + 1]
                tokens = torch.tensor(window[:-1], dtype=torch.long, device="cuda").unsqueeze(0)
                _ = llama.model.forward(tokens, start_pos=0)
    finally:
        model_impl.set_analysis_hook(None)


def collect_results_for_groups(
    starts: List[int],
    seq_len: int,
    token_ids: List[int],
    llama: Llama,
    layer_idx: int,
    groups: Sequence[Tuple[str, Sequence[str]]],
) -> List[SubspaceResult]:
    results: List[SubspaceResult] = []

    for group_name, site_names in groups:
        collectors = make_collectors(site_names)
        run_layer_collection_group(
            starts=starts,
            seq_len=seq_len,
            token_ids=token_ids,
            llama=llama,
            layer_idx=layer_idx,
            group_name=group_name,
            collectors=collectors,
        )
        for site in site_names:
            collector = collectors[site]
            results.append(
                collector.finalize(
                    key=f"layer{layer_idx}.{site}",
                    layer=layer_idx,
                    site=site,
                )
            )

    return results


def render_markdown(
    title: str,
    description_lines: Sequence[str],
    results: List[SubspaceResult],
    report_path: Path,
    seq_len: int,
    samples: int,
    elapsed_sec: float,
    layer_start: int,
    layer_end: int,
    site_order: Sequence[str],
) -> None:
    by_site: Dict[str, List[SubspaceResult]] = {}
    for result in results:
        by_site.setdefault(result.site, []).append(result)
    for site in by_site:
        by_site[site].sort(key=lambda x: x.layer)

    lines: List[str] = []
    lines.append(f"# {title}")
    lines.append("")
    lines.append("- Dataset: `wikitext-2-raw-v1 (test)`")
    lines.append(f"- Sequence length: `{seq_len}`")
    lines.append(f"- Sample count: `{samples}`")
    lines.append(f"- Layer range: `{layer_start}..{layer_end}`")
    lines.append("- Covariance: `exact` (all samples, streaming `X^T X` accumulation)")
    lines.append(f"- Analysis runtime: `{elapsed_sec:.3f} s`")
    lines.append("")
    lines.extend(description_lines)
    lines.append("")
    lines.append("## Metric Guide")
    lines.append("- `k95`: principal components needed for 95% explained variance.")
    lines.append("- `PR(%)`: participation ratio normalized by feature dimension.")
    lines.append("- `Top1/5/10`: cumulative explained variance by top components.")
    lines.append("")

    for site in site_order:
        rows = by_site.get(site, [])
        if not rows:
            continue
        lines.append(f"## {site}")
        lines.append("")
        lines.append("|Layer|dim|seen|used|k90|k95|k99|PR(%)|Top1|Top5|Top10|norm_mean|norm_std|")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in rows:
            pr_pct = 100.0 * (row.participation_ratio / max(row.feature_dim, 1))
            lines.append(
                f"|{row.layer}|{row.feature_dim}|{row.vectors_seen}|{row.vectors_used}|"
                f"{row.k90}|{row.k95}|{row.k99}|{pr_pct:.2f}%|"
                f"{row.top1_ratio:.4f}|{row.top5_ratio:.4f}|{row.top10_ratio:.4f}|"
                f"{row.norm_mean:.4f}|{row.norm_std:.4f}|"
            )
        lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = build_parser().parse_args()
    set_dist_env()
    random.seed(FIXED_SEED)
    torch.manual_seed(FIXED_SEED)

    tokenizer_path = args.tokenizer_path or str(Path(args.ckpt_dir) / "tokenizer.model")
    llama = Llama.build(
        ckpt_dir=args.ckpt_dir,
        tokenizer_path=tokenizer_path,
        max_seq_len=args.seq_len,
        max_batch_size=1,
    )

    n_layers = len(llama.model.layers)
    layer_start = max(0, args.layer_start)
    layer_end = n_layers - 1 if args.layer_end < 0 else min(args.layer_end, n_layers - 1)
    if layer_start > layer_end:
        raise ValueError(f"Invalid layer range: {layer_start}..{layer_end}")

    token_ids, cache_stats = load_or_build_token_cache(llama)
    if cache_stats["cache_hit"]:
        print(f"Token cache hit: {TOKEN_CACHE_PATH}")
        print(f"Token cache load time: {cache_stats['cache_load_sec']:.3f} s")
    else:
        print(f"Token cache created: {TOKEN_CACHE_PATH}")
        print(f"Load+tokenize: {cache_stats['load_plus_tokenize_sec']:.3f} s")
        print(f"Tokenize only: {cache_stats['tokenize_sec']:.3f} s")
    print(f"Tokenized test corpus length: {len(token_ids)}")

    starts = get_sample_starts(token_ids, seq_len=args.seq_len, samples=args.samples, seed=FIXED_SEED)
    print(f"Collecting activations with seq_len={args.seq_len}, samples={len(starts)}")
    print(f"Exact streaming covariance mode, layers={layer_start}..{layer_end}")

    input_results: List[SubspaceResult] = []
    output_results: List[SubspaceResult] = []
    t0 = time.perf_counter()

    for layer_idx in range(layer_start, layer_end + 1):
        print(f"\n[Layer {layer_idx}] collecting input stats...")
        input_results.extend(
            collect_results_for_groups(
                starts=starts,
                seq_len=args.seq_len,
                token_ids=token_ids,
                llama=llama,
                layer_idx=layer_idx,
                groups=INPUT_SITE_GROUPS,
            )
        )

        print(f"[Layer {layer_idx}] collecting output stats...")
        output_results.extend(
            collect_results_for_groups(
                starts=starts,
                seq_len=args.seq_len,
                token_ids=token_ids,
                llama=llama,
                layer_idx=layer_idx,
                groups=OUTPUT_SITE_GROUPS,
            )
        )

    elapsed = time.perf_counter() - t0

    render_markdown(
        title="Activation Input Subspace Analysis",
        description_lines=[
            "## Scope",
            "- `attn_qkv_in` is the shared input to `Wq`, `Wk`, and `Wv`.",
            "- `attn_o_in` is the input to the output projection `Wo`.",
            "- `ffn_w1w3_in` is the shared input to `W1` and `W3`.",
            "- `ffn_w2_in` is the gated FFN activation entering `W2`.",
        ],
        results=input_results,
        report_path=Path(args.input_report_path),
        seq_len=args.seq_len,
        samples=len(starts),
        elapsed_sec=elapsed,
        layer_start=layer_start,
        layer_end=layer_end,
        site_order=INPUT_SITE_ORDER,
    )
    render_markdown(
        title="Activation Output Subspace Analysis",
        description_lines=[
            "## Scope",
            "- Each section reports the output activation produced by the corresponding original weight.",
            "- `q_out`, `k_out`, `v_out`, `o_out` come from attention projections.",
            "- `w1_out`, `w3_out`, `w2_out` come from FFN projections.",
        ],
        results=output_results,
        report_path=Path(args.output_report_path),
        seq_len=args.seq_len,
        samples=len(starts),
        elapsed_sec=elapsed,
        layer_start=layer_start,
        layer_end=layer_end,
        site_order=OUTPUT_SITE_ORDER,
    )
    print(f"\nSubspace analysis done in {elapsed:.3f} s")
    print(f"Input report saved to: {args.input_report_path}")
    print(f"Output report saved to: {args.output_report_path}")


if __name__ == "__main__":
    main()
