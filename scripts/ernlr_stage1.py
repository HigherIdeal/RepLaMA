import argparse
import json
import math
import os
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from datasets import load_dataset
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.effective_model import EffectiveLinear, EffectiveTransformer, parse_trial_rank_report
from model.generation import Llama
import model.model as model_impl


FIXED_SEED = 99
WEIGHT_ORDER = ("Wq", "Wk", "Wv", "Wo", "W1", "W3", "W2")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ERNLR stage1 local reconstruction training")
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "cfg" / "ernlr_stage1.yaml"),
        help="path to YAML config",
    )
    return parser


def set_dist_env() -> None:
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: str | Path) -> Dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(path_str: str | None) -> str | None:
    if path_str is None:
        return None
    return str((ROOT / path_str).resolve()) if not os.path.isabs(path_str) else path_str


def load_text_dataset(dataset_cfg: Dict[str, Any], split: str) -> str:
    dataset = load_dataset(
        dataset_cfg["name"],
        dataset_cfg.get("config_name"),
        split=split,
    )
    text_field = dataset_cfg.get("text_field", "text")
    texts = [x for x in dataset[text_field] if isinstance(x, str) and x.strip()]
    if not texts:
        raise ValueError("No non-empty text entries found in the configured dataset.")
    return "\n\n".join(texts)


def load_or_build_token_cache(
    llama: Llama,
    dataset_cfg: Dict[str, Any],
    split: str,
    cache_path_str: str,
) -> list[int]:
    cache_path = Path(resolve_path(cache_path_str))
    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu")
        return payload["token_ids"]

    text = load_text_dataset(dataset_cfg, split)
    token_ids = llama.tokenizer.encode(text, bos=True, eos=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"token_ids": token_ids}, cache_path)
    return token_ids


def sample_start_indices(
    token_ids: list[int],
    seq_len: int,
    count: int,
    rng: random.Random,
) -> list[int]:
    if len(token_ids) < seq_len + 1:
        raise ValueError(f"Tokenized corpus too short: {len(token_ids)} < {seq_len + 1}.")
    max_start = len(token_ids) - (seq_len + 1)
    all_starts = list(range(max_start + 1))
    if count >= len(all_starts):
        return all_starts
    return rng.sample(all_starts, k=count)


def build_token_batch(token_ids: list[int], starts: list[int], seq_len: int, device: str) -> torch.Tensor:
    windows = [token_ids[start : start + seq_len] for start in starts]
    return torch.tensor(windows, dtype=torch.long, device=device)


def build_token_target_batch(
    token_ids: list[int],
    starts: list[int],
    seq_len: int,
    device: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    inputs = []
    targets = []
    for start in starts:
        window = token_ids[start : start + seq_len + 1]
        inputs.append(window[:-1])
        targets.append(window[1:])
    return (
        torch.tensor(inputs, dtype=torch.long, device=device),
        torch.tensor(targets, dtype=torch.long, device=device),
    )


def resolve_amp_context(device: str, amp_dtype: str):
    if device != "cuda":
        return nullcontext()
    if amp_dtype == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if amp_dtype == "fp16":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def set_model_kv_cache_usage(transformer: torch.nn.Module, enabled: bool) -> None:
    for layer in transformer.layers:
        if hasattr(layer, "attention") and hasattr(layer.attention, "use_cache"):
            layer.attention.use_cache = enabled


def freeze_non_effective_parameters(
    student_model: EffectiveTransformer,
    freeze_trunk: bool,
    train_alpha: bool,
) -> None:
    for param in student_model.parameters():
        param.requires_grad = False
    for module in student_model.modules():
        if isinstance(module, EffectiveLinear):
            if module.residual_down is not None:
                for param in module.residual_down.parameters():
                    param.requires_grad = True
            if module.residual_up is not None:
                for param in module.residual_up.parameters():
                    param.requires_grad = True
            module.trunk_v.requires_grad_(not freeze_trunk)
            module.trunk_s.requires_grad_(not freeze_trunk)
            module.trunk_u.requires_grad_(not freeze_trunk)
            module.alpha.requires_grad_(train_alpha)


def iter_effective_linears(module: torch.nn.Module) -> Iterable[EffectiveLinear]:
    for child in module.modules():
        if isinstance(child, EffectiveLinear):
            yield child


def effective_forward(module: torch.nn.Module, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if isinstance(module, EffectiveLinear):
        output, residual_output = module(x, return_residual=True)
        return output, module.residual_penalty(residual_output)
    output = model_impl.apply_linear(module, x)
    return output, output.new_zeros(())


def cosine_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_flat = pred.float().reshape(-1, pred.shape[-1])
    target_flat = target.float().reshape(-1, target.shape[-1])
    return 1.0 - F.cosine_similarity(pred_flat, target_flat, dim=-1).mean()


def combine_loss_terms(
    pred: torch.Tensor,
    target: torch.Tensor,
    residual_penalty: torch.Tensor,
    loss_cfg: Dict[str, Any],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mse = F.mse_loss(pred.float(), target.float())
    cos = cosine_loss(pred, target)
    reg = residual_penalty.float()
    total = (
        float(loss_cfg["mse_weight"]) * mse
        + float(loss_cfg["cosine_weight"]) * cos
        + float(loss_cfg["residual_weight"]) * reg
    )
    return total, mse.detach(), cos.detach(), reg.detach()


def prepare_freqs_and_mask(model: torch.nn.Module, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor | None]:
    _bsz, seqlen = tokens.shape
    freqs_cis = model.freqs_cis.to(tokens.device)[:seqlen]

    mask = None
    if seqlen > 1:
        mask = torch.full((seqlen, seqlen), float("-inf"), device=tokens.device)
        mask = torch.triu(mask, diagonal=1)
        mask = torch.hstack([torch.zeros((seqlen, 0), device=tokens.device), mask])
    return freqs_cis, mask


def attention_output_before_wo(
    attention_module: torch.nn.Module,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    freqs_cis: torch.Tensor,
    mask: torch.Tensor | None,
) -> torch.Tensor:
    bsz, seqlen, _ = q.shape
    q = q.view(bsz, seqlen, attention_module.n_local_heads, attention_module.head_dim)
    k = k.view(bsz, seqlen, attention_module.n_local_kv_heads, attention_module.head_dim)
    v = v.view(bsz, seqlen, attention_module.n_local_kv_heads, attention_module.head_dim)
    q, k = model_impl.apply_rotary_emb(q, k, freqs_cis=freqs_cis)
    keys = model_impl.repeat_kv(k, attention_module.n_rep)
    values = model_impl.repeat_kv(v, attention_module.n_rep)
    q = q.transpose(1, 2)
    keys = keys.transpose(1, 2)
    values = values.transpose(1, 2)
    scores = torch.matmul(q, keys.transpose(2, 3)) / math.sqrt(attention_module.head_dim)
    if mask is not None:
        scores = scores + mask
    scores = F.softmax(scores.float(), dim=-1).type_as(q)
    output = torch.matmul(scores, values)
    return output.transpose(1, 2).contiguous().view(bsz, seqlen, -1)


def compute_stage1_local_loss(
    teacher_model: torch.nn.Module,
    student_model: EffectiveTransformer,
    tokens: torch.Tensor,
    loss_cfg: Dict[str, Any],
    amp_dtype: str,
    device: str,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    freqs_cis, mask = prepare_freqs_and_mask(teacher_model, tokens)

    total_loss = torch.zeros((), device=tokens.device, dtype=torch.float32)
    total_mse = 0.0
    total_cos = 0.0
    total_reg = 0.0
    site_count = 0

    with torch.no_grad():
        teacher_hidden = teacher_model.tok_embeddings(tokens)

    amp_context = resolve_amp_context(device, amp_dtype)
    with amp_context:
        for teacher_layer, student_layer in zip(teacher_model.layers, student_model.layers):
            with torch.no_grad():
                attn_input = teacher_layer.attention_norm(teacher_hidden)
                tq = model_impl.apply_linear(teacher_layer.attention.wq, attn_input)
                tk = model_impl.apply_linear(teacher_layer.attention.wk, attn_input)
                tv = model_impl.apply_linear(teacher_layer.attention.wv, attn_input)

            sq, reg_q = effective_forward(student_layer.attention.wq, attn_input)
            sk, reg_k = effective_forward(student_layer.attention.wk, attn_input)
            sv, reg_v = effective_forward(student_layer.attention.wv, attn_input)

            for pred, target, reg in (
                (sq, tq, reg_q),
                (sk, tk, reg_k),
                (sv, tv, reg_v),
            ):
                loss_term, mse_term, cos_term, reg_term = combine_loss_terms(pred, target, reg, loss_cfg)
                total_loss = total_loss + loss_term
                total_mse += float(mse_term.item())
                total_cos += float(cos_term.item())
                total_reg += float(reg_term.item())
                site_count += 1

            with torch.no_grad():
                teacher_attn_pre_wo = attention_output_before_wo(
                    teacher_layer.attention,
                    tq,
                    tk,
                    tv,
                    freqs_cis=freqs_cis,
                    mask=mask,
                )
                to = model_impl.apply_linear(teacher_layer.attention.wo, teacher_attn_pre_wo)
                teacher_hidden = teacher_hidden + to

            so, reg_o = effective_forward(student_layer.attention.wo, teacher_attn_pre_wo)
            loss_term, mse_term, cos_term, reg_term = combine_loss_terms(so, to, reg_o, loss_cfg)
            total_loss = total_loss + loss_term
            total_mse += float(mse_term.item())
            total_cos += float(cos_term.item())
            total_reg += float(reg_term.item())
            site_count += 1

            with torch.no_grad():
                ffn_input = teacher_layer.ffn_norm(teacher_hidden)
                tw1 = model_impl.apply_linear(teacher_layer.feed_forward.w1, ffn_input)
                tw3 = model_impl.apply_linear(teacher_layer.feed_forward.w3, ffn_input)
                teacher_gated = F.silu(tw1) * tw3
                tw2 = model_impl.apply_linear(teacher_layer.feed_forward.w2, teacher_gated)
                teacher_hidden = teacher_hidden + tw2

            sw1, reg_w1 = effective_forward(student_layer.feed_forward.w1, ffn_input)
            sw3, reg_w3 = effective_forward(student_layer.feed_forward.w3, ffn_input)
            sw2, reg_w2 = effective_forward(student_layer.feed_forward.w2, teacher_gated)

            for pred, target, reg in (
                (sw1, tw1, reg_w1),
                (sw3, tw3, reg_w3),
                (sw2, tw2, reg_w2),
            ):
                loss_term, mse_term, cos_term, reg_term = combine_loss_terms(pred, target, reg, loss_cfg)
                total_loss = total_loss + loss_term
                total_mse += float(mse_term.item())
                total_cos += float(cos_term.item())
                total_reg += float(reg_term.item())
                site_count += 1

    total_loss = total_loss / max(site_count, 1)
    metrics = {
        "mse": total_mse / max(site_count, 1),
        "cos": total_cos / max(site_count, 1),
        "reg": total_reg / max(site_count, 1),
        "sites": float(site_count),
    }
    return total_loss, metrics


@torch.inference_mode()
def compute_ppl_for_model(
    model: torch.nn.Module,
    token_ids: list[int],
    starts: list[int],
    seq_len: int,
    batch_size: int,
    device: str,
) -> float:
    total_nll = 0.0
    total_tokens = 0

    for offset in range(0, len(starts), batch_size):
        batch_starts = starts[offset : offset + batch_size]
        tokens, targets = build_token_target_batch(token_ids, batch_starts, seq_len, device)
        logits = model.forward(tokens, start_pos=0)
        loss = F.cross_entropy(
            input=logits.transpose(1, 2),
            target=targets,
            reduction="sum",
        )
        total_nll += float(loss.item())
        total_tokens += targets.numel()

    return math.exp(total_nll / max(total_tokens, 1))


def main() -> None:
    args = build_parser().parse_args()
    cfg = load_config(args.config)

    set_dist_env()
    seed = int(cfg.get("seed", FIXED_SEED))
    set_seed(seed)

    device = cfg.get("device", "cuda")
    model_cfg = cfg["model"]
    dataset_cfg = cfg["dataset"]
    target_cfg = cfg["target"]
    train_cfg = cfg["train"]
    eval_cfg = cfg["eval"]
    loss_cfg = cfg["loss"]

    output_dir = Path(resolve_path(cfg["save"]["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_path = resolve_path(model_cfg.get("tokenizer_path"))
    ckpt_dir = resolve_path(model_cfg["ckpt_dir"])
    if tokenizer_path is None:
        tokenizer_path = str(Path(ckpt_dir) / "tokenizer.model")

    max_batch_size = max(int(train_cfg["batch_size"]), int(eval_cfg["batch_size"]))
    max_seq_len = max(int(train_cfg["seq_len"]), int(eval_cfg["seq_len"]))
    llama = Llama.build(
        ckpt_dir=ckpt_dir,
        tokenizer_path=tokenizer_path,
        max_seq_len=max_seq_len,
        max_batch_size=max_batch_size,
    )
    teacher_model = llama.model
    teacher_model.eval()
    set_model_kv_cache_usage(teacher_model, enabled=False)

    train_token_ids = load_or_build_token_cache(
        llama,
        dataset_cfg,
        str(dataset_cfg["train_split"]),
        str(dataset_cfg["train_token_cache_path"]),
    )
    val_token_ids = load_or_build_token_cache(
        llama,
        dataset_cfg,
        str(dataset_cfg["validation_split"]),
        str(dataset_cfg["validation_token_cache_path"]),
    )

    student_model = EffectiveTransformer.from_trial_report(
        base_transformer=teacher_model,
        report_path=resolve_path(target_cfg["rank_report_path"]),
        residual_rank=int(target_cfg["residual_rank"]),
        alpha_init=float(target_cfg["alpha_init"]),
        freeze_trunk=bool(target_cfg["freeze_trunk"]),
        train_alpha=bool(target_cfg["train_alpha"]),
    ).to(device)
    set_model_kv_cache_usage(student_model, enabled=False)
    freeze_non_effective_parameters(
        student_model,
        freeze_trunk=bool(target_cfg["freeze_trunk"]),
        train_alpha=bool(target_cfg["train_alpha"]),
    )
    student_model.train()

    trainable_params = [param for param in student_model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )

    steps_per_epoch = math.ceil(int(train_cfg["samples_per_epoch"]) / int(train_cfg["batch_size"]))
    log_every = int(train_cfg.get("log_every", 1))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    train_rng = random.Random(seed)
    validation_rng = random.Random(seed)
    validation_starts = sample_start_indices(
        val_token_ids,
        int(eval_cfg["seq_len"]),
        int(eval_cfg["samples"]),
        validation_rng,
    )
    train_eval_starts = sample_start_indices(
        train_token_ids,
        int(eval_cfg["seq_len"]),
        int(eval_cfg.get("train_samples", eval_cfg["samples"])),
        random.Random(seed),
    )

    original_validation_ppl = compute_ppl_for_model(
        model=teacher_model,
        token_ids=val_token_ids,
        starts=validation_starts,
        seq_len=int(eval_cfg["seq_len"]),
        batch_size=int(eval_cfg["batch_size"]),
        device=device,
    )
    original_train_ppl = compute_ppl_for_model(
        model=teacher_model,
        token_ids=train_token_ids,
        starts=train_eval_starts,
        seq_len=int(eval_cfg["seq_len"]),
        batch_size=int(eval_cfg["batch_size"]),
        device=device,
    )

    best_validation_ppl = float("inf")
    best_loss = float("inf")
    history = []
    global_step = 0
    rank_map = parse_trial_rank_report(resolve_path(target_cfg["rank_report_path"]))

    print(
        f"Stage1 target: all layers/all weights, residual_rank={target_cfg['residual_rank']}, "
        f"freeze_trunk={target_cfg['freeze_trunk']}"
    )
    print(f"Saving checkpoints to: {output_dir}")
    print(
        f"Train split={dataset_cfg['train_split']} samples/epoch={train_cfg['samples_per_epoch']}, "
        f"Validation split={dataset_cfg['validation_split']} samples={eval_cfg['samples']}"
    )
    print(f"Original train PPL     : {original_train_ppl:.6f}")
    print(f"Original validation PPL: {original_validation_ppl:.6f}")

    for epoch in range(int(train_cfg["epochs"])):
        progress = tqdm(range(steps_per_epoch), desc=f"epoch{epoch}", unit="step")
        epoch_loss = 0.0
        epoch_mse = 0.0
        epoch_cos = 0.0
        epoch_reg = 0.0

        for step_idx in progress:
            starts = sample_start_indices(
                token_ids=train_token_ids,
                seq_len=int(train_cfg["seq_len"]),
                count=int(train_cfg["batch_size"]),
                rng=train_rng,
            )
            tokens = build_token_batch(train_token_ids, starts, int(train_cfg["seq_len"]), device)

            optimizer.zero_grad(set_to_none=True)
            loss, metrics = compute_stage1_local_loss(
                teacher_model=teacher_model,
                student_model=student_model,
                tokens=tokens,
                loss_cfg=loss_cfg,
                amp_dtype=str(train_cfg.get("amp_dtype", "bf16")),
                device=device,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
            optimizer.step()

            loss_value = float(loss.item())
            epoch_loss += loss_value
            epoch_mse += metrics["mse"]
            epoch_cos += metrics["cos"]
            epoch_reg += metrics["reg"]
            global_step += 1
            best_loss = min(best_loss, loss_value)

            if step_idx % log_every == 0:
                progress.set_postfix(
                    loss=f"{loss_value:.6f}",
                    mse=f"{metrics['mse']:.6f}",
                    cos=f"{metrics['cos']:.6f}",
                )

        student_model.eval()
        train_ppl = compute_ppl_for_model(
            model=student_model,
            token_ids=train_token_ids,
            starts=train_eval_starts,
            seq_len=int(eval_cfg["seq_len"]),
            batch_size=int(eval_cfg["batch_size"]),
            device=device,
        )
        validation_ppl = compute_ppl_for_model(
            model=student_model,
            token_ids=val_token_ids,
            starts=validation_starts,
            seq_len=int(eval_cfg["seq_len"]),
            batch_size=int(eval_cfg["batch_size"]),
            device=device,
        )
        student_model.train()

        avg_epoch_loss = epoch_loss / max(steps_per_epoch, 1)
        avg_epoch_mse = epoch_mse / max(steps_per_epoch, 1)
        avg_epoch_cos = epoch_cos / max(steps_per_epoch, 1)
        avg_epoch_reg = epoch_reg / max(steps_per_epoch, 1)
        train_ppl_delta = train_ppl - original_train_ppl
        train_ppl_delta_pct = 100.0 * train_ppl_delta / max(original_train_ppl, 1e-12)
        ppl_delta = validation_ppl - original_validation_ppl
        ppl_delta_pct = 100.0 * ppl_delta / max(original_validation_ppl, 1e-12)

        history_entry = {
            "epoch": epoch,
            "avg_epoch_loss": avg_epoch_loss,
            "avg_epoch_mse": avg_epoch_mse,
            "avg_epoch_cos": avg_epoch_cos,
            "avg_epoch_reg": avg_epoch_reg,
            "train_ppl": train_ppl,
            "original_train_ppl": original_train_ppl,
            "train_ppl_delta": train_ppl_delta,
            "train_ppl_delta_pct": train_ppl_delta_pct,
            "validation_ppl": validation_ppl,
            "original_validation_ppl": original_validation_ppl,
            "validation_ppl_delta": ppl_delta,
            "validation_ppl_delta_pct": ppl_delta_pct,
        }
        history.append(history_entry)

        if validation_ppl < best_validation_ppl:
            best_validation_ppl = validation_ppl
            torch.save(
                {
                    "state_dict": student_model.state_dict(),
                    "config": cfg,
                    "rank_map": rank_map,
                    "history": history,
                    "best_validation_ppl": best_validation_ppl,
                    "global_step": global_step,
                },
                output_dir / "best.pt",
            )

        torch.save(
            {
                "state_dict": student_model.state_dict(),
                "config": cfg,
                "rank_map": rank_map,
                "history": history,
                "best_validation_ppl": best_validation_ppl,
                "best_loss": best_loss,
                "global_step": global_step,
                "epoch": epoch,
            },
            output_dir / f"epoch_{epoch:02d}.pt",
        )

        print(
            f"Epoch {epoch} summary: "
            f"avg_loss={avg_epoch_loss:.6f}, "
            f"train_ppl={train_ppl:.6f}, "
            f"train_delta={train_ppl_delta:+.6f} ({train_ppl_delta_pct:+.2f}%), "
            f"validation_ppl={validation_ppl:.6f}, "
            f"delta={ppl_delta:+.6f} ({ppl_delta_pct:+.2f}%)"
        )

    final_path = output_dir / "final.pt"
    torch.save(
        {
            "state_dict": student_model.state_dict(),
            "config": cfg,
            "rank_map": rank_map,
            "history": history,
            "best_validation_ppl": best_validation_ppl,
            "best_loss": best_loss,
            "global_step": global_step,
        },
        final_path,
    )

    summary = {
        "original_train_ppl": original_train_ppl,
        "original_validation_ppl": original_validation_ppl,
        "best_validation_ppl": best_validation_ppl,
        "best_loss": best_loss,
        "epochs": int(train_cfg["epochs"]),
        "global_step": global_step,
    }
    with (output_dir / "run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with (output_dir / "run_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    print("Stage1 training complete.")
    print(f"Original train PPL     : {original_train_ppl:.6f}")
    print(f"Original validation PPL: {original_validation_ppl:.6f}")
    print(f"Best validation PPL    : {best_validation_ppl:.6f}")
    print(f"Final checkpoint       : {final_path}")


if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
