import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import nn

from model.model import (
    ModelArgs,
    apply_rotary_emb,
    emit_analysis,
    linear_matmul,
    repeat_kv,
)


WEIGHT_NAME_ORDER = ("Wq", "Wk", "Wv", "Wo", "W1", "W3", "W2")


@dataclass
class EffectiveLinearConfig:
    rank: int
    residual_rank: int = 32
    alpha_init: float = 0.0
    freeze_trunk: bool = True
    train_alpha: bool = True


def parse_trial_rank_report(report_path: str | Path) -> Dict[int, Dict[str, int]]:
    path = Path(report_path)
    text = path.read_text(encoding="utf-8")
    rank_map: Dict[int, Dict[str, int]] = {}
    in_table = False

    for line in text.splitlines():
        if line.startswith("## Target Layer x Weight Final Rank"):
            in_table = True
            continue
        if in_table and line.startswith("## "):
            break
        if not in_table or not line.startswith("|"):
            continue
        if line.startswith("|Layer|") or line.startswith("|---:|"):
            continue

        parts = [part.strip() for part in line.strip().strip("|").split("|")]
        if len(parts) != len(WEIGHT_NAME_ORDER) + 1 or not parts[0].isdigit():
            continue

        layer_idx = int(parts[0])
        layer_ranks: Dict[str, int] = {}
        for weight_name, cell in zip(WEIGHT_NAME_ORDER, parts[1:]):
            rank_token = cell.split(" ", 1)[0]
            layer_ranks[weight_name] = int(rank_token)
        rank_map[layer_idx] = layer_ranks

    if not rank_map:
        raise ValueError(f"No rank table found in {path}.")
    return rank_map


def _truncated_svd(weight: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    weight_fp32 = weight.detach().float()
    max_rank = min(weight_fp32.shape)
    use_rank = max(1, min(rank, max_rank))
    u, s, vh = torch.linalg.svd(weight_fp32, full_matrices=False)
    return u[:, :use_rank].contiguous(), s[:use_rank].contiguous(), vh[:use_rank].contiguous()


class EffectiveLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        residual_rank: int = 32,
        alpha_init: float = 0.0,
        freeze_trunk: bool = True,
        train_alpha: bool = True,
    ) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError(f"rank must be positive, got {rank}")

        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.residual_rank = max(0, residual_rank)

        self.trunk_v = nn.Parameter(torch.empty(rank, in_features), requires_grad=not freeze_trunk)
        self.trunk_s = nn.Parameter(torch.empty(rank), requires_grad=not freeze_trunk)
        self.trunk_u = nn.Parameter(torch.empty(out_features, rank), requires_grad=not freeze_trunk)

        if self.residual_rank > 0:
            self.residual_down = nn.Linear(in_features, self.residual_rank, bias=False)
            self.residual_up = nn.Linear(self.residual_rank, out_features, bias=False)
            nn.init.kaiming_uniform_(self.residual_down.weight, a=5**0.5)
            nn.init.zeros_(self.residual_up.weight)
        else:
            self.residual_down = None
            self.residual_up = None

        self.alpha = nn.Parameter(
            torch.tensor(float(alpha_init), dtype=torch.float32),
            requires_grad=train_alpha,
        )

    @classmethod
    def from_weight(cls, weight: torch.Tensor, config: EffectiveLinearConfig) -> "EffectiveLinear":
        out_features, in_features = weight.shape
        u_r, s_r, vh_r = _truncated_svd(weight, config.rank)
        module = cls(
            in_features=in_features,
            out_features=out_features,
            rank=u_r.shape[1],
            residual_rank=config.residual_rank,
            alpha_init=config.alpha_init,
            freeze_trunk=config.freeze_trunk,
            train_alpha=config.train_alpha,
        )
        module.trunk_v.data.copy_(vh_r)
        module.trunk_s.data.copy_(s_r)
        module.trunk_u.data.copy_(u_r)
        return module

    def forward(self, x: torch.Tensor, return_residual: bool = False):
        trunk_hidden = F.linear(x, self.trunk_v)
        trunk_hidden = trunk_hidden * self.trunk_s
        trunk_output = F.linear(trunk_hidden, self.trunk_u)

        residual_output = None
        if self.residual_down is not None and self.residual_up is not None:
            residual_hidden = F.silu(self.residual_down(x))
            residual_output = self.residual_up(residual_hidden)
            output = trunk_output + self.alpha.to(trunk_output.dtype) * residual_output
        else:
            output = trunk_output

        if return_residual:
            if residual_output is None:
                residual_output = torch.zeros_like(output)
            return output, residual_output
        return output

    def residual_penalty(self, residual_output: Optional[torch.Tensor] = None) -> torch.Tensor:
        if residual_output is None:
            return self.alpha.new_zeros(())
        return residual_output.float().pow(2).mean()

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, residual_rank={self.residual_rank}"
        )


def maybe_build_effective_linear(
    base_linear: nn.Module,
    rank: Optional[int],
    residual_rank: int,
    alpha_init: float,
    freeze_trunk: bool,
    train_alpha: bool,
) -> nn.Module:
    if rank is None:
        return copy.deepcopy(base_linear)
    config = EffectiveLinearConfig(
        rank=rank,
        residual_rank=residual_rank,
        alpha_init=alpha_init,
        freeze_trunk=freeze_trunk,
        train_alpha=train_alpha,
    )
    return EffectiveLinear.from_weight(base_linear.weight, config)


class EffectiveAttention(nn.Module):
    def __init__(
        self,
        base_attention: nn.Module,
        layer_id: int,
        layer_rank_map: Dict[str, int],
        residual_rank: int,
        alpha_init: float,
        freeze_trunk: bool,
        train_alpha: bool,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.n_kv_heads = base_attention.n_kv_heads
        self.n_local_heads = base_attention.n_local_heads
        self.n_local_kv_heads = base_attention.n_local_kv_heads
        self.n_rep = base_attention.n_rep
        self.head_dim = base_attention.head_dim
        self.use_cache = getattr(base_attention, "use_cache", True)

        self.wq = maybe_build_effective_linear(
            base_attention.wq,
            layer_rank_map.get("Wq"),
            residual_rank,
            alpha_init,
            freeze_trunk,
            train_alpha,
        )
        self.wk = maybe_build_effective_linear(
            base_attention.wk,
            layer_rank_map.get("Wk"),
            residual_rank,
            alpha_init,
            freeze_trunk,
            train_alpha,
        )
        self.wv = maybe_build_effective_linear(
            base_attention.wv,
            layer_rank_map.get("Wv"),
            residual_rank,
            alpha_init,
            freeze_trunk,
            train_alpha,
        )
        self.wo = maybe_build_effective_linear(
            base_attention.wo,
            layer_rank_map.get("Wo"),
            residual_rank,
            alpha_init,
            freeze_trunk,
            train_alpha,
        )

        self.cache_k = base_attention.cache_k.detach().clone()
        self.cache_v = base_attention.cache_v.detach().clone()

    def forward(
        self,
        x: torch.Tensor,
        start_pos: int,
        freqs_cis: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        emit_analysis(self.layer_id, "attn_qkv_in", x)

        xq = self.wq(x)
        emit_analysis(self.layer_id, "q_out", xq)
        xk = self.wk(x)
        emit_analysis(self.layer_id, "k_out", xk)
        xv = self.wv(x)
        emit_analysis(self.layer_id, "v_out", xv)

        xq = xq.view(bsz, seqlen, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)

        xq, xk = apply_rotary_emb(xq, xk, freqs_cis=freqs_cis)

        if self.use_cache:
            self.cache_k = self.cache_k.to(xq)
            self.cache_v = self.cache_v.to(xq)
            self.cache_k[:bsz, start_pos : start_pos + seqlen] = xk
            self.cache_v[:bsz, start_pos : start_pos + seqlen] = xv
            keys = self.cache_k[:bsz, : start_pos + seqlen]
            values = self.cache_v[:bsz, : start_pos + seqlen]
        else:
            keys = xk
            values = xv
        keys = repeat_kv(keys, self.n_rep)
        values = repeat_kv(values, self.n_rep)

        xq = xq.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)
        scores = torch.matmul(xq, keys.transpose(2, 3)) / (self.head_dim ** 0.5)
        if mask is not None:
            scores = scores + mask
        scores = F.softmax(scores.float(), dim=-1).type_as(xq)
        output = torch.matmul(scores, values)
        output = output.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        emit_analysis(self.layer_id, "attn_o_in", output)
        xo = self.wo(output)
        emit_analysis(self.layer_id, "o_out", xo)
        return xo


class EffectiveFeedForward(nn.Module):
    def __init__(
        self,
        base_feed_forward: nn.Module,
        layer_id: int,
        layer_rank_map: Dict[str, int],
        residual_rank: int,
        alpha_init: float,
        freeze_trunk: bool,
        train_alpha: bool,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.w1 = maybe_build_effective_linear(
            base_feed_forward.w1,
            layer_rank_map.get("W1"),
            residual_rank,
            alpha_init,
            freeze_trunk,
            train_alpha,
        )
        self.w2 = maybe_build_effective_linear(
            base_feed_forward.w2,
            layer_rank_map.get("W2"),
            residual_rank,
            alpha_init,
            freeze_trunk,
            train_alpha,
        )
        self.w3 = maybe_build_effective_linear(
            base_feed_forward.w3,
            layer_rank_map.get("W3"),
            residual_rank,
            alpha_init,
            freeze_trunk,
            train_alpha,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emit_analysis(self.layer_id, "ffn_w1w3_in", x)
        x1 = self.w1(x)
        emit_analysis(self.layer_id, "w1_out", x1)
        x3 = self.w3(x)
        emit_analysis(self.layer_id, "w3_out", x3)
        gated = F.silu(x1) * x3
        emit_analysis(self.layer_id, "ffn_w2_in", gated)
        x2 = self.w2(gated)
        emit_analysis(self.layer_id, "w2_out", x2)
        return x2


class EffectiveTransformerBlock(nn.Module):
    def __init__(
        self,
        base_block: nn.Module,
        layer_rank_map: Dict[str, int],
        residual_rank: int,
        alpha_init: float,
        freeze_trunk: bool,
        train_alpha: bool,
    ) -> None:
        super().__init__()
        self.layer_id = base_block.layer_id
        self.attention = EffectiveAttention(
            base_attention=base_block.attention,
            layer_id=self.layer_id,
            layer_rank_map=layer_rank_map,
            residual_rank=residual_rank,
            alpha_init=alpha_init,
            freeze_trunk=freeze_trunk,
            train_alpha=train_alpha,
        )
        self.feed_forward = EffectiveFeedForward(
            base_feed_forward=base_block.feed_forward,
            layer_id=self.layer_id,
            layer_rank_map=layer_rank_map,
            residual_rank=residual_rank,
            alpha_init=alpha_init,
            freeze_trunk=freeze_trunk,
            train_alpha=train_alpha,
        )
        self.attention_norm = copy.deepcopy(base_block.attention_norm)
        self.ffn_norm = copy.deepcopy(base_block.ffn_norm)

    def forward(
        self,
        x: torch.Tensor,
        start_pos: int,
        freqs_cis: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        h = x + self.attention(self.attention_norm(x), start_pos, freqs_cis, mask)
        out = h + self.feed_forward(self.ffn_norm(h))
        return out


class EffectiveTransformer(nn.Module):
    def __init__(
        self,
        base_transformer: nn.Module,
        rank_map: Dict[int, Dict[str, int]],
        residual_rank: int = 32,
        alpha_init: float = 0.0,
        freeze_trunk: bool = True,
        train_alpha: bool = True,
    ) -> None:
        super().__init__()
        self.params: ModelArgs = copy.deepcopy(base_transformer.params)
        self.vocab_size = base_transformer.vocab_size
        self.n_layers = base_transformer.n_layers
        self.tok_embeddings = copy.deepcopy(base_transformer.tok_embeddings)
        self.layers = nn.ModuleList(
            [
                EffectiveTransformerBlock(
                    base_block=base_transformer.layers[layer_id],
                    layer_rank_map=rank_map.get(layer_id, {}),
                    residual_rank=residual_rank,
                    alpha_init=alpha_init,
                    freeze_trunk=freeze_trunk,
                    train_alpha=train_alpha,
                )
                for layer_id in range(self.n_layers)
            ]
        )
        self.norm = copy.deepcopy(base_transformer.norm)
        self.output = copy.deepcopy(base_transformer.output)
        self.freqs_cis = base_transformer.freqs_cis.detach().clone()

    @classmethod
    def from_trial_report(
        cls,
        base_transformer: nn.Module,
        report_path: str | Path,
        residual_rank: int = 32,
        alpha_init: float = 0.0,
        freeze_trunk: bool = True,
        train_alpha: bool = True,
    ) -> "EffectiveTransformer":
        rank_map = parse_trial_rank_report(report_path)
        return cls(
            base_transformer=base_transformer,
            rank_map=rank_map,
            residual_rank=residual_rank,
            alpha_init=alpha_init,
            freeze_trunk=freeze_trunk,
            train_alpha=train_alpha,
        )

    def forward(self, tokens: torch.Tensor, start_pos: int) -> torch.Tensor:
        _bsz, seqlen = tokens.shape
        h = self.tok_embeddings(tokens)
        self.freqs_cis = self.freqs_cis.to(h.device)
        freqs_cis = self.freqs_cis[start_pos : start_pos + seqlen]

        mask = None
        if seqlen > 1:
            mask = torch.full((seqlen, seqlen), float("-inf"), device=tokens.device)
            mask = torch.triu(mask, diagonal=1)
            mask = torch.hstack(
                [torch.zeros((seqlen, start_pos), device=tokens.device), mask]
            ).type_as(h)

        for layer in self.layers:
            h = layer(h, start_pos, freqs_cis, mask)
        h = self.norm(h)
        return linear_matmul(h, self.output.weight).float()
