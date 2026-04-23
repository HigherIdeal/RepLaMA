import argparse
import gc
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
DEFAULT_CACHE_DIR = ROOT / ".cache" / "subspace_analysis"
DEFAULT_REPORT_DIR = ROOT / "reports"
DEFAULT_STATS_ROOT = ROOT / "reports" / "analysis_stats"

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
SMALL_SITE_ORDER = [
    "attn_qkv_in",
    "attn_o_in",
    "ffn_w2_in",
    "q_out",
    "k_out",
    "v_out",
    "o_out",
    "w2_out",
]
LARGE_SITE_ORDER = [
    "ffn_w1w3_in",
    "w1_out",
    "w3_out",
]
ALL_SITE_ORDER = SMALL_SITE_ORDER + LARGE_SITE_ORDER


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
    def __init__(self, accum_device: str = "cuda", accum_dtype: torch.dtype = torch.float32):
        self.accum_device = torch.device(accum_device)
        self.accum_dtype = accum_dtype
        self.feature_dim = 0
        self.vectors_seen = 0
        self.vectors_used = 0
        self.element_count = 0
        self.sum_vec: torch.Tensor | None = None
        self.xtx: torch.Tensor | None = None
        self.sum_elements: torch.Tensor | None = None
        self.sumsq_elements: torch.Tensor | None = None
        self.sum_norm: torch.Tensor | None = None
        self.sumsq_norm: torch.Tensor | None = None

    def update(self, x: torch.Tensor) -> None:
        flat = x.detach().reshape(-1, x.shape[-1]).to(device=self.accum_device, dtype=self.accum_dtype)
        n, d = flat.shape
        self.feature_dim = d
        self.vectors_seen += n
        self.vectors_used += n
        self.element_count += n * d

        if self.sum_vec is None:
            self.sum_vec = torch.zeros(d, dtype=self.accum_dtype, device=self.accum_device)
        self.sum_vec += flat.sum(dim=0)

        if self.xtx is None:
            self.xtx = torch.zeros((d, d), dtype=self.accum_dtype, device=self.accum_device)
        self.xtx += flat.t().matmul(flat)

        if self.sum_elements is None:
            self.sum_elements = torch.zeros((), dtype=self.accum_dtype, device=self.accum_device)
            self.sumsq_elements = torch.zeros((), dtype=self.accum_dtype, device=self.accum_device)
            self.sum_norm = torch.zeros((), dtype=self.accum_dtype, device=self.accum_device)
            self.sumsq_norm = torch.zeros((), dtype=self.accum_dtype, device=self.accum_device)

        self.sum_elements += flat.sum()
        self.sumsq_elements += flat.square().sum()

        norms = torch.linalg.vector_norm(flat, dim=1)
        self.sum_norm += norms.sum()
        self.sumsq_norm += norms.square().sum()

    def state_dict(self) -> Dict[str, object]:
        return {
            "feature_dim": self.feature_dim,
            "vectors_seen": self.vectors_seen,
            "vectors_used": self.vectors_used,
            "element_count": self.element_count,
            "sum_vec": None if self.sum_vec is None else self.sum_vec.detach().cpu(),
            "xtx": None if self.xtx is None else self.xtx.detach().cpu(),
            "sum_elements": None if self.sum_elements is None else self.sum_elements.detach().cpu(),
            "sumsq_elements": None if self.sumsq_elements is None else self.sumsq_elements.detach().cpu(),
            "sum_norm": None if self.sum_norm is None else self.sum_norm.detach().cpu(),
            "sumsq_norm": None if self.sumsq_norm is None else self.sumsq_norm.detach().cpu(),
        }

    @staticmethod
    def finalize_from_state(state: Dict[str, object], key: str, layer: int, site: str) -> SubspaceResult:
        vectors_seen = int(state["vectors_seen"])
        vectors_used = int(state["vectors_used"])
        feature_dim = int(state["feature_dim"])
        element_count = int(state["element_count"])
        sum_vec = state["sum_vec"]
        xtx = state["xtx"]
        sum_elements = state["sum_elements"]
        sumsq_elements = state["sumsq_elements"]
        sum_norm = state["sum_norm"]
        sumsq_norm = state["sumsq_norm"]
        if (
            vectors_seen < 2
            or sum_vec is None
            or xtx is None
            or sum_elements is None
            or sumsq_elements is None
            or sum_norm is None
            or sumsq_norm is None
        ):
            raise RuntimeError(f"Insufficient vectors for {key}.")

        n = vectors_seen
        sum_vec = sum_vec.double()
        xtx = xtx.double()
        sum_elements = float(sum_elements.item())
        sumsq_elements = float(sumsq_elements.item())
        sum_norm = float(sum_norm.item())
        sumsq_norm = float(sumsq_norm.item())

        mean_vec = sum_vec / n
        cov = xtx / n - torch.outer(mean_vec, mean_vec)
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

        value_mean = sum_elements / max(element_count, 1)
        ex2 = sumsq_elements / max(element_count, 1)
        value_std = math.sqrt(max(0.0, ex2 - value_mean * value_mean))

        norm_mean = sum_norm / max(n, 1)
        en2 = sumsq_norm / max(n, 1)
        norm_std = math.sqrt(max(0.0, en2 - norm_mean * norm_mean))

        return SubspaceResult(
            key=key,
            layer=layer,
            site=site,
            feature_dim=feature_dim,
            vectors_seen=vectors_seen,
            vectors_used=vectors_used,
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

    def finalize(self, key: str, layer: int, site: str) -> SubspaceResult:
        if (
            self.vectors_seen < 2
            or self.sum_vec is None
            or self.xtx is None
            or self.sum_elements is None
            or self.sumsq_elements is None
            or self.sum_norm is None
            or self.sumsq_norm is None
        ):
            raise RuntimeError(f"Insufficient vectors for {key}.")

        n = self.vectors_seen
        sum_vec = self.sum_vec.detach().cpu().double()
        xtx = self.xtx.detach().cpu().double()
        sum_elements = float(self.sum_elements.detach().cpu().item())
        sumsq_elements = float(self.sumsq_elements.detach().cpu().item())
        sum_norm = float(self.sum_norm.detach().cpu().item())
        sumsq_norm = float(self.sumsq_norm.detach().cpu().item())

        mean_vec = sum_vec / n
        cov = xtx / n - torch.outer(mean_vec, mean_vec)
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

        value_mean = sum_elements / max(self.element_count, 1)
        ex2 = sumsq_elements / max(self.element_count, 1)
        value_std = math.sqrt(max(0.0, ex2 - value_mean * value_mean))

        norm_mean = sum_norm / max(n, 1)
        en2 = sumsq_norm / max(n, 1)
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
        "--dataset",
        choices=["wikitext2", "c4"],
        default="wikitext2",
        help="text source used to build the token pool for random windows.",
    )
    parser.add_argument(
        "--c4-split",
        type=str,
        default="validation",
        help="C4 split to use when --dataset c4 (for example: train, validation).",
    )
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
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--token-cache-path", type=str, default=None)
    parser.add_argument("--stats-dir", type=str, default=None)
    parser.add_argument("--input-report-path", type=str, default=None)
    parser.add_argument("--output-report-path", type=str, default=None)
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


def get_dataset_tag(dataset_name: str, c4_split: str) -> str:
    if dataset_name == "wikitext2":
        return "wikitext2_test"
    if dataset_name == "c4":
        return f"c4_{c4_split}"
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def get_dataset_label(dataset_name: str, c4_split: str) -> str:
    if dataset_name == "wikitext2":
        return "wikitext-2-raw-v1 (test)"
    if dataset_name == "c4":
        return f"allenai/c4 (en/{c4_split}, shuffled stream, seed={FIXED_SEED})"
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def resolve_token_cache_path(args: argparse.Namespace) -> Path:
    if args.token_cache_path:
        return Path(args.token_cache_path)
    return DEFAULT_CACHE_DIR / f"{get_dataset_tag(args.dataset, args.c4_split)}_tokens.pt"


def resolve_stats_dir(args: argparse.Namespace) -> Path:
    if args.stats_dir:
        return Path(args.stats_dir)
    if args.dataset == "wikitext2":
        return DEFAULT_STATS_ROOT
    return DEFAULT_REPORT_DIR / args.dataset / "analysis_stats"


def resolve_input_report_path(args: argparse.Namespace) -> Path:
    if args.input_report_path:
        return Path(args.input_report_path)
    if args.dataset == "wikitext2":
        return DEFAULT_REPORT_DIR / "analysis_input.md"
    return DEFAULT_REPORT_DIR / args.dataset / "analysis_input.md"


def resolve_output_report_path(args: argparse.Namespace) -> Path:
    if args.output_report_path:
        return Path(args.output_report_path)
    if args.dataset == "wikitext2":
        return DEFAULT_REPORT_DIR / "analysis_output.md"
    return DEFAULT_REPORT_DIR / args.dataset / "analysis_output.md"


def load_or_build_token_cache(
    llama: Llama,
    dataset_name: str,
    c4_split: str,
    seq_len: int,
    samples: int,
    seed: int,
    cache_path: Path,
) -> Tuple[List[int], Dict[str, float | bool | int | str]]:
    if cache_path.exists():
        t0 = time.perf_counter()
        payload = torch.load(cache_path, map_location="cpu")
        return payload["token_ids"], {"cache_hit": True, "cache_load_sec": time.perf_counter() - t0}

    if dataset_name == "wikitext2":
        t0 = time.perf_counter()
        text = load_wikitext2_test_text()
        tokenize_t0 = time.perf_counter()
        token_ids = llama.tokenizer.encode(text, bos=True, eos=True)
        tokenize_sec = time.perf_counter() - tokenize_t0
        elapsed = time.perf_counter() - t0
        payload = {"token_ids": token_ids, "dataset": dataset_name}
        stats: Dict[str, float | bool | int | str] = {
            "cache_hit": False,
            "load_plus_tokenize_sec": elapsed,
            "tokenize_sec": tokenize_sec,
        }
    elif dataset_name == "c4":
        target_token_count = max(seq_len + 1, samples * (seq_len + 1))
        t0 = time.perf_counter()
        dataset = load_dataset("allenai/c4", "en", split=c4_split, streaming=True)
        dataset = dataset.shuffle(seed=seed, buffer_size=10_000)
        dataset_load_sec = time.perf_counter() - t0

        tokenize_sec = 0.0
        token_ids: List[int] = []
        docs_used = 0
        for row in dataset:
            text = row["text"].strip()
            if not text:
                continue
            doc_t0 = time.perf_counter()
            encoded = llama.tokenizer.encode(text, bos=(docs_used == 0), eos=True)
            tokenize_sec += time.perf_counter() - doc_t0
            if not encoded:
                continue
            token_ids.extend(encoded)
            docs_used += 1
            if len(token_ids) >= target_token_count:
                break
        elapsed = time.perf_counter() - t0
        if len(token_ids) < seq_len + 1:
            raise RuntimeError(
                f"C4 token pool too small after sampling: {len(token_ids)} < {seq_len + 1}."
            )
        payload = {
            "token_ids": token_ids,
            "dataset": dataset_name,
            "c4_split": c4_split,
            "docs_used": docs_used,
            "target_token_count": target_token_count,
            "seed": seed,
        }
        stats = {
            "cache_hit": False,
            "load_plus_tokenize_sec": elapsed,
            "dataset_load_sec": dataset_load_sec,
            "tokenize_sec": tokenize_sec,
            "docs_used": docs_used,
            "target_token_count": target_token_count,
            "token_pool_tokens": len(token_ids),
        }
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    return token_ids, stats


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


def make_layered_collectors(
    layer_indices: Sequence[int],
    site_names: Sequence[str],
) -> Dict[int, Dict[str, ExactCovCollector]]:
    return {
        layer_idx: {site: ExactCovCollector() for site in site_names}
        for layer_idx in layer_indices
    }


def batch_starts(starts: List[int], batch_size: int) -> Sequence[List[int]]:
    for i in range(0, len(starts), batch_size):
        yield starts[i : i + batch_size]


def run_global_collection(
    starts: List[int],
    seq_len: int,
    token_ids: List[int],
    llama: Llama,
    layer_indices: Sequence[int],
    batch_size: int,
    collectors_by_layer: Dict[int, Dict[str, ExactCovCollector]],
    site_names: Sequence[str],
) -> None:
    target_layers = set(layer_indices)
    target_sites = set(site_names)
    site_summary = ",".join(site_names)

    def analysis_hook(hook_layer_idx: int, site: str, tensor: torch.Tensor) -> None:
        if hook_layer_idx in target_layers and site in target_sites:
            collectors_by_layer[hook_layer_idx][site].update(tensor)

    model_impl.set_analysis_hook(analysis_hook)
    try:
        with torch.inference_mode():
            progress = tqdm(
                batch_starts(starts, batch_size),
                total=(len(starts) + batch_size - 1) // batch_size,
                desc=f"all_layers:small_sites[{site_summary}]",
                unit="batch",
            )
            for start_batch in progress:
                batch_tokens = []
                for start in start_batch:
                    window = token_ids[start : start + seq_len + 1]
                    batch_tokens.append(window[:-1])
                tokens = torch.tensor(batch_tokens, dtype=torch.long, device="cuda")
                _ = llama.model.forward(tokens, start_pos=0)
    finally:
        model_impl.set_analysis_hook(None)


def run_layer_collection(
    starts: List[int],
    seq_len: int,
    token_ids: List[int],
    llama: Llama,
    layer_idx: int,
    batch_size: int,
    collectors: Dict[str, ExactCovCollector],
    site_names: Sequence[str],
) -> None:
    target_sites = set(site_names)
    site_summary = ",".join(site_names)

    def analysis_hook(hook_layer_idx: int, site: str, tensor: torch.Tensor) -> None:
        if hook_layer_idx == layer_idx and site in target_sites:
            collectors[site].update(tensor)

    model_impl.set_analysis_hook(analysis_hook)
    try:
        with torch.inference_mode():
            progress = tqdm(
                batch_starts(starts, batch_size),
                total=(len(starts) + batch_size - 1) // batch_size,
                desc=f"layer{layer_idx}:large_sites[{site_summary}]",
                unit="batch",
            )
            for start_batch in progress:
                batch_tokens = []
                for start in start_batch:
                    window = token_ids[start : start + seq_len + 1]
                    batch_tokens.append(window[:-1])
                tokens = torch.tensor(batch_tokens, dtype=torch.long, device="cuda")
                _ = llama.model.forward(tokens, start_pos=0)
    finally:
        model_impl.set_analysis_hook(None)


def finalize_collectors(
    layer_idx: int,
    collectors: Dict[str, ExactCovCollector],
    site_names: Sequence[str],
    stats_dir: Path,
) -> None:
    stats_dir.mkdir(parents=True, exist_ok=True)
    for site in site_names:
        collector = collectors[site]
        torch.save(collector.state_dict(), stats_dir / f"layer{layer_idx}_{site}.pt")
        del collectors[site]


def collect_results_hybrid(
    starts: List[int],
    seq_len: int,
    token_ids: List[int],
    llama: Llama,
    layer_indices: Sequence[int],
    batch_size: int,
    stats_dir: Path,
) -> None:

    small_collectors = make_layered_collectors(layer_indices, SMALL_SITE_ORDER)
    run_global_collection(
        starts=starts,
        seq_len=seq_len,
        token_ids=token_ids,
        llama=llama,
        layer_indices=layer_indices,
        batch_size=batch_size,
        collectors_by_layer=small_collectors,
        site_names=SMALL_SITE_ORDER,
    )

    for layer_idx in layer_indices:
        finalize_collectors(
            layer_idx=layer_idx,
            collectors=small_collectors[layer_idx],
            site_names=SMALL_SITE_ORDER,
            stats_dir=stats_dir,
        )

    for layer_idx in layer_indices:
        large_collectors = make_collectors(LARGE_SITE_ORDER)
        run_layer_collection(
            starts=starts,
            seq_len=seq_len,
            token_ids=token_ids,
            llama=llama,
            layer_idx=layer_idx,
            batch_size=batch_size,
            collectors=large_collectors,
            site_names=LARGE_SITE_ORDER,
        )
        finalize_collectors(
            layer_idx=layer_idx,
            collectors=large_collectors,
            site_names=LARGE_SITE_ORDER,
            stats_dir=stats_dir,
        )


def load_results_from_stats(
    stats_dir: Path,
    layer_indices: Sequence[int],
    site_order: Sequence[str],
) -> List[SubspaceResult]:
    results: List[SubspaceResult] = []
    for layer_idx in layer_indices:
        for site in site_order:
            stats_path = stats_dir / f"layer{layer_idx}_{site}.pt"
            if not stats_path.exists():
                raise FileNotFoundError(f"Missing stats file: {stats_path}")
            state = torch.load(stats_path, map_location="cpu")
            results.append(
                ExactCovCollector.finalize_from_state(
                    state=state,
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
    dataset_label: str,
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
    lines.append(f"- Dataset: `{dataset_label}`")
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
        max_batch_size=args.batch_size,
    )

    n_layers = len(llama.model.layers)
    layer_start = max(0, args.layer_start)
    layer_end = n_layers - 1 if args.layer_end < 0 else min(args.layer_end, n_layers - 1)
    if layer_start > layer_end:
        raise ValueError(f"Invalid layer range: {layer_start}..{layer_end}")

    dataset_label = get_dataset_label(args.dataset, args.c4_split)
    token_cache_path = resolve_token_cache_path(args)
    stats_dir = resolve_stats_dir(args)
    input_report_path = resolve_input_report_path(args)
    output_report_path = resolve_output_report_path(args)

    token_ids, cache_stats = load_or_build_token_cache(
        llama=llama,
        dataset_name=args.dataset,
        c4_split=args.c4_split,
        seq_len=args.seq_len,
        samples=args.samples,
        seed=FIXED_SEED,
        cache_path=token_cache_path,
    )
    if cache_stats["cache_hit"]:
        print(f"Token cache hit: {token_cache_path}")
        print(f"Token cache load time: {cache_stats['cache_load_sec']:.3f} s")
    else:
        print(f"Token cache created: {token_cache_path}")
        print(f"Load+tokenize: {cache_stats['load_plus_tokenize_sec']:.3f} s")
        if "dataset_load_sec" in cache_stats:
            print(f"Dataset load time: {cache_stats['dataset_load_sec']:.3f} s")
        print(f"Tokenize only: {cache_stats['tokenize_sec']:.3f} s")
        if "docs_used" in cache_stats:
            print(
                f"C4 shuffled documents used: {cache_stats['docs_used']} "
                f"(token pool: {cache_stats['token_pool_tokens']}, target: {cache_stats['target_token_count']})"
            )
    print(f"Tokenized corpus length: {len(token_ids)}")

    starts = get_sample_starts(token_ids, seq_len=args.seq_len, samples=args.samples, seed=FIXED_SEED)
    print(f"Collecting activations with seq_len={args.seq_len}, samples={len(starts)}")
    print(
        f"Exact streaming covariance mode, layers={layer_start}..{layer_end}, "
        f"batch_size={args.batch_size} (hybrid small-site global pass + large-site per-layer pass)"
    )

    t0 = time.perf_counter()
    layer_indices = list(range(layer_start, layer_end + 1))
    print(f"Small sites (global pass): {', '.join(SMALL_SITE_ORDER)}")
    print(f"Large sites (per-layer pass): {', '.join(LARGE_SITE_ORDER)}")
    print(f"Saving sufficient statistics to: {stats_dir}")
    collect_results_hybrid(
        starts=starts,
        seq_len=args.seq_len,
        token_ids=token_ids,
        llama=llama,
        layer_indices=layer_indices,
        batch_size=args.batch_size,
        stats_dir=stats_dir,
    )
    del token_ids
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("Collection done. Cleared intermediate memory and loading saved stats for reporting...")
    input_results = load_results_from_stats(stats_dir=stats_dir, layer_indices=layer_indices, site_order=INPUT_SITE_ORDER)
    output_results = load_results_from_stats(
        stats_dir=stats_dir,
        layer_indices=layer_indices,
        site_order=OUTPUT_SITE_ORDER,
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
        report_path=input_report_path,
        dataset_label=dataset_label,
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
        report_path=output_report_path,
        dataset_label=dataset_label,
        seq_len=args.seq_len,
        samples=len(starts),
        elapsed_sec=elapsed,
        layer_start=layer_start,
        layer_end=layer_end,
        site_order=OUTPUT_SITE_ORDER,
    )
    print(f"\nSubspace analysis done in {elapsed:.3f} s")
    print(f"Stats saved to: {stats_dir}")
    print(f"Input report saved to: {input_report_path}")
    print(f"Output report saved to: {output_report_path}")


if __name__ == "__main__":
    main()
