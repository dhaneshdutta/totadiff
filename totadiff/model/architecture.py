import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from typing import Optional, Tuple, Dict

from .config import TotaDiffConfig


class ZCRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.float().pow(2).mean(-1, keepdim=True)
        normed = x * torch.rsqrt(variance + self.eps).type_as(x)
        return (1.0 + self.scale) * normed


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 2048, theta: float = 100000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int):
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, x: torch.Tensor, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.cos_cached.shape[0]:
            self._build_cache(seq_len)
        return self.cos_cached[:seq_len], self.sin_cached[:seq_len]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    return (x * cos) + (rotate_half(x) * sin)


def fwht(x: torch.Tensor) -> torch.Tensor:
    orig_shape = x.shape
    n = orig_shape[-1]
    assert (n & (n - 1) == 0) and n > 0, "dimension must be power of 2"
    h = 1
    v = x.reshape(-1, n).clone()
    while h < n:
        v = v.view(-1, n // (2 * h), 2, h)
        a = v[:, :, 0, :]
        b = v[:, :, 1, :]
        v = torch.cat([a + b, a - b], dim=2)
        h *= 2
    return (v.view(orig_shape) / math.sqrt(n)).type_as(x)


def get_walsh_hadamard_matrix(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    assert (n & (n - 1) == 0) and n > 0, "dimension must be power of 2"
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    h = h / np.sqrt(n)
    return torch.from_numpy(h).to(device=device, dtype=dtype)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, intermediate_dim: int):
        super().__init__()
        self.d_model = d_model
        self.intermediate_dim = intermediate_dim
        self.gate_proj = nn.Linear(d_model, intermediate_dim, bias=False)
        self.up_proj = nn.Linear(d_model, intermediate_dim, bias=False)
        self.down_proj = nn.Linear(intermediate_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class WalshHadamardMLP(nn.Module):
    def __init__(self, d_model: int, hada_dim: int, use_butterfly: bool = True):
        super().__init__()
        self.d_model = d_model
        self.hada_dim = hada_dim
        self.pad_dim = hada_dim - d_model
        self.use_butterfly = use_butterfly
        self.d1 = nn.Parameter(torch.ones(hada_dim))
        self.d2 = nn.Parameter(torch.ones(hada_dim))
        self.d3 = nn.Parameter(torch.full((hada_dim,), 0.02))
        self.register_buffer("H", None, persistent=False)

    def _get_H(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.H is None or self.H.device != device or self.H.dtype != dtype:
            self.H = get_walsh_hadamard_matrix(self.hada_dim, device, dtype)
        return self.H

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_dim > 0:
            z = F.pad(x, (0, self.pad_dim))
        else:
            z = x

        if self.use_butterfly:
            z = fwht(z * self.d1)
            z = fwht(F.silu(z * self.d2))
        else:
            H = self._get_H(x.device, x.dtype)
            z = (z * self.d1) @ H
            z = F.silu(z * self.d2) @ H

        out = z * self.d3
        if self.pad_dim > 0:
            out = out[..., :self.d_model]
        return out


_ENGRAM_SEED = 0x9E3779B9
_ENGRAM_PRIME = 0x01000193
ENGRAM_CONV_TAPS = 4


def hash_ngram_indices(tokens: torch.Tensor, orders: Tuple[int, ...], heads: int, slots: int) -> torch.Tensor:
    B, T = tokens.shape
    u = tokens.to(torch.int64)
    all_indices = []

    for oi, order in enumerate(orders):
        for h in range(heads):
            seed = (_ENGRAM_SEED * (oi * heads + h + 1)) & 0xFFFFFFFF
            acc = torch.full_like(u, seed)
            for j in range(order):
                shifted = F.pad(u[:, :-j] if j > 0 else u, (j, 0)) if j > 0 else u
                acc = ((acc ^ shifted) * _ENGRAM_PRIME) & 0xFFFFFFFF
            acc = acc ^ (acc >> 15)
            idx = (acc % slots).to(torch.long)
            all_indices.append(idx)

    return torch.stack(all_indices, dim=-1)


class EngramMemory(nn.Module):
    def __init__(self, d_model: int, num_tables: int, slots: int, sub_dim: int, dilation: int = 1):
        super().__init__()
        self.d_model = d_model
        self.num_tables = num_tables
        self.slots = slots
        self.sub_dim = sub_dim
        self.dilation = dilation
        self.tables = nn.Parameter(torch.randn(num_tables, slots, sub_dim) * 0.02)
        self.key_proj = nn.Linear(num_tables * sub_dim, d_model, bias=False)
        self.value_proj = nn.Linear(num_tables * sub_dim, d_model, bias=False)
        taps_init = torch.zeros(ENGRAM_CONV_TAPS, d_model)
        taps_init[0] = 1.0
        self.taps = nn.Parameter(taps_init)

    def forward(self, indices: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, N = indices.shape
        fetched = [self.tables[i][indices[..., i]] for i in range(self.num_tables)]
        e = torch.cat(fetched, dim=-1)
        k = self.key_proj(e)
        v = self.value_proj(e)

        out_v = torch.zeros_like(v)
        for j in range(ENGRAM_CONV_TAPS):
            offset = j * self.dilation
            shifted = v if offset == 0 else (F.pad(v[:, :-offset], (0, 0, offset, 0)) if offset < T else torch.zeros_like(v))
            out_v = out_v + self.taps[j] * shifted

        return k, out_v


class TimestepEmbedding(nn.Module):
    def __init__(self, embed_dim: int, out_dim: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        if timesteps.dim() == 0:
            timesteps = timesteps.unsqueeze(0)
        half_dim = self.embed_dim // 2
        exponent = -math.log(10000.0) * torch.arange(half_dim, device=timesteps.device).float() / half_dim
        freqs = torch.exp(exponent)
        args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0) * 1000.0
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(embedding)


class MultiHeadAttention(nn.Module):
    def __init__(self, config: TotaDiffConfig):
        super().__init__()
        self.d_model = config.d_model
        self.attn_dim = config.attn_dim
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.attn_dim // config.num_heads
        self.kv_dim = self.num_kv_heads * self.head_dim

        self.q_proj = nn.Linear(config.d_model, config.attn_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, self.kv_dim, bias=False)
        self.gate_proj = nn.Linear(config.d_model, config.attn_dim, bias=False)
        self.out_proj = nn.Linear(config.attn_dim, config.d_model, bias=False)
        self.q_norm = ZCRMSNorm(self.head_dim)
        self.k_norm = ZCRMSNorm(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # gqa repeat
        if self.num_heads > self.num_kv_heads:
            repeats = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attention_mask, is_causal=False
        )
        out = out.transpose(1, 2).contiguous().view(B, T, self.attn_dim)
        gate = torch.sigmoid(self.gate_proj(x))
        return self.out_proj(out * gate)


class DiffusionBlock(nn.Module):
    def __init__(self, config: TotaDiffConfig):
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.pre_attn_norm = ZCRMSNorm(config.d_model)
        self.self_attn = MultiHeadAttention(config)
        self.post_attn_norm = ZCRMSNorm(config.d_model)
        self.attn_gate = nn.Parameter(torch.zeros(1))

        self.pre_mlp_norm = ZCRMSNorm(config.d_model)
        if getattr(config, "mlp_type", "swiglu") == "swiglu":
            self.mlp = SwiGLU(config.d_model, config.intermediate_dim)
        elif getattr(config, "mlp_type", "swiglu") == "hadamard" or config.use_hadamard_mlp:
            self.mlp = WalshHadamardMLP(config.d_model, config.hadamard_dim)
        else:
            self.mlp = nn.Sequential(
                nn.Linear(config.d_model, config.intermediate_dim, bias=False),
                nn.GELU(),
                nn.Linear(config.intermediate_dim, config.d_model, bias=False),
            )
        self.time_mod = nn.Linear(config.time_embed_dim, config.d_model * 2, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        time_emb: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        engram_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        t_scale, t_shift = self.time_mod(time_emb).unsqueeze(1).chunk(2, dim=-1)

        if engram_kv is not None:
            ek, ev = engram_kv
            x_norm = F.normalize(x, dim=-1)
            ek_norm = F.normalize(ek, dim=-1)
            alpha = torch.sigmoid(torch.sum(x_norm * ek_norm, dim=-1, keepdim=True) / math.sqrt(self.d_model))
            x = x + alpha * ev

        skip = x
        h = self.pre_attn_norm(x) * (1.0 + t_scale) + t_shift
        attn_out = self.self_attn(h, cos, sin, attention_mask=attention_mask)
        attn_out = self.post_attn_norm(attn_out)
        x = skip + torch.sigmoid(self.attn_gate) * attn_out

        skip = x
        h = self.pre_mlp_norm(x)
        mlp_out = self.mlp(h)
        x = skip + mlp_out
        return x


def sinkhorn_iterations(logits: torch.Tensor, iters: int = 10) -> torch.Tensor:
    log_p = logits
    for _ in range(iters):
        log_p = log_p - torch.logsumexp(log_p, dim=-1, keepdim=True)
        log_p = log_p - torch.logsumexp(log_p, dim=-2, keepdim=True)
    return torch.exp(log_p)


class SimpleDiffusionAttentionNetwork(nn.Module):
    def __init__(self, config: TotaDiffConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.embed_scale = math.sqrt(config.d_model)
        head_dim = config.attn_dim // config.num_heads
        self.rope = RotaryEmbedding(head_dim, max_seq_len=config.max_seq_len, theta=config.rope_theta)
        self.time_embedder = TimestepEmbedding(config.time_embed_dim, config.time_embed_dim)

        self.engrams = nn.ModuleDict()
        num_tables = len(config.engram_orders) * config.engram_heads
        for layer_idx in config.engram_layers:
            self.engrams[str(layer_idx)] = EngramMemory(
                d_model=config.d_model,
                num_tables=num_tables,
                slots=config.engram_slots,
                sub_dim=config.engram_sub_dim,
            )

        self.layers = nn.ModuleList([DiffusionBlock(config) for _ in range(config.num_layers)])
        self.final_norm = ZCRMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight  # tied weights
        self.confidence_proj = nn.Linear(config.d_model, 1)
        self.gradient_checkpointing = False

    def gradient_checkpointing_enable(self):
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self):
        self.gradient_checkpointing = False

    def _get_engram_indices(self, tokens: torch.Tensor) -> torch.Tensor:
        return hash_ngram_indices(
            tokens, self.config.engram_orders, self.config.engram_heads, self.config.engram_slots
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        timesteps: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B, T = input_ids.shape
        x = self.embedding(input_ids) * self.embed_scale
        cos, sin = self.rope(x, T)
        time_emb = self.time_embedder(timesteps)

        engram_indices = self._get_engram_indices(input_ids) if len(self.engrams) > 0 else None

        for i, layer in enumerate(self.layers):
            engram_kv = None
            if str(i) in self.engrams and engram_indices is not None:
                engram_kv = self.engrams[str(i)](engram_indices)

            if self.gradient_checkpointing and self.training:
                def make_custom_forward(mod):
                    def custom_forward(*args):
                        return mod(*args)
                    return custom_forward

                x = cp.checkpoint(
                    make_custom_forward(layer),
                    x,
                    time_emb,
                    cos,
                    sin,
                    attention_mask,
                    engram_kv,
                    use_reentrant=False,
                )
            else:
                x = layer(
                    x,
                    time_emb=time_emb,
                    cos=cos,
                    sin=sin,
                    attention_mask=attention_mask,
                    engram_kv=engram_kv,
                )

        x = self.final_norm(x)
        logits = self.lm_head(x)
        confidence = torch.sigmoid(self.confidence_proj(x)).squeeze(-1)

        return {
            "logits": logits,
            "confidence": confidence,
            "hidden_states": x,
        }
