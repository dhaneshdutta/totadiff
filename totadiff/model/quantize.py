import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, Any


@np.vectorize
def _lloyd_max_gaussian(bits: int, samples: int = 200000, iters: int = 100) -> np.ndarray:
    levels = 1 << bits
    x = np.sort(np.random.RandomState(42).randn(samples))
    c = x[((np.arange(levels) + 0.5) / levels * samples).astype(int)].astype(np.float64)
    for _ in range(iters):
        bnd = (c[:-1] + c[1:]) / 2.0
        idx = np.searchsorted(bnd, x)
        for k in range(levels):
            m = idx == k
            if m.any():
                c[k] = x[m].mean()
    return np.sort(c)


TERNARY_CB = np.array([-1.2240064, 0.0, 1.2240064], dtype=np.float32)


def get_cq_codebook(bits: int, group_size: int = 128) -> np.ndarray:
    if bits == 2:
        cb = np.array([-1.414, -0.471, 0.471, 1.414], dtype=np.float32)
    elif bits == 4:
        cb = np.linspace(-2.1, 2.1, 16, dtype=np.float32)
    elif bits == 3:
        cb = np.linspace(-1.8, 1.8, 8, dtype=np.float32)
    else:
        cb = np.linspace(-2.0, 2.0, 1 << bits, dtype=np.float32)
    return (cb / np.sqrt(group_size)).astype(np.float32)


def quantize_tensor_group(
    tensor: torch.Tensor,
    group_size: int = 128,
    bits: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    orig_shape = tensor.shape
    device = tensor.device

    in_dim = orig_shape[-1]
    pad = (-in_dim) % group_size
    padded = F.pad(tensor, (0, pad)) if pad > 0 else tensor

    groups = padded.view(-1, group_size).float()
    qmax = (1 << (bits - 1)) - 1
    absmax = groups.abs().max(dim=-1, keepdim=True)[0]
    scales = torch.where(absmax > 0, absmax / qmax, torch.tensor(1.0, device=device))

    quant_int = torch.clamp(torch.round(groups / scales), -qmax - 1, qmax).to(torch.int8)
    return quant_int.view(padded.shape)[:, :in_dim], scales.view(padded.shape[0], -1)


def fake_quantize(tensor: torch.Tensor, group_size: int = 128, bits: int = 4) -> torch.Tensor:
    orig_shape = tensor.shape
    in_dim = orig_shape[-1]
    pad = (-in_dim) % group_size
    padded = F.pad(tensor, (0, pad)) if pad > 0 else tensor

    groups = padded.view(-1, group_size).float()
    qmax = (1 << (bits - 1)) - 1
    absmax = groups.abs().max(dim=-1, keepdim=True)[0]
    scales = torch.where(absmax > 0, absmax / qmax, torch.ones_like(absmax))

    q = torch.clamp(torch.round(groups / scales), -qmax - 1, qmax) * scales
    q = q.view(padded.shape).type_as(tensor)
    if pad > 0:
        q = q[..., :in_dim]

    return tensor + (q - tensor).detach()


def quantize_weight_with_meta(name: str, param: torch.Tensor, bits: int = 4, group_size: int = 128) -> Optional[Dict[str, Any]]:
    if param.dim() != 2 or param.numel() < group_size:
        return None

    w = param.data.cpu().half()
    indices, scales = quantize_tensor_group(w, group_size=group_size, bits=bits)
    scales_fp16 = scales.half()

    return {
        "indices": indices.numpy().tobytes(),
        "scales": scales_fp16.numpy().tobytes(),
        "indices_dtype": "int8",
        "scales_dtype": "float16",
        "bits": bits,
        "group_size": group_size,
        "shape": w.shape,
    }


def dequantize_weight(q_dict: Dict[str, Any]) -> torch.Tensor:
    indices_bytes = q_dict["indices"]
    scales_bytes = q_dict["scales"]
    group_size = q_dict["group_size"]
    orig_dim = q_dict.get("orig_dim", 2)
    orig_shape = list(q_dict.get("orig_shape", q_dict.get("shape", [])))
    flat_shape = list(q_dict.get("shape", []))
    device = q_dict.get("_device", "cpu")

    indices_np = np.frombuffer(indices_bytes, dtype=np.int8).copy()
    scales_np = np.frombuffer(scales_bytes, dtype=np.float16).copy()

    out_dim = flat_shape[0]
    in_dim_total = flat_shape[1] if len(flat_shape) > 1 else 1
    scales_np = scales_np.reshape(out_dim, -1)
    actual_groups = scales_np.shape[1]
    actual_group_size = in_dim_total // actual_groups

    indices_np = indices_np.reshape(out_dim, in_dim_total)
    indices_t = torch.from_numpy(indices_np).float()
    scales_t = torch.from_numpy(scales_np).float()

    if actual_group_size != group_size:
        expanded = indices_t.view(out_dim, actual_groups, actual_group_size)
        expanded = expanded * scales_t.unsqueeze(-1)
    else:
        expanded = indices_t.view(out_dim, -1, group_size)
        expanded = expanded * scales_t.unsqueeze(-1)

    expanded = expanded.view(out_dim, -1)[:, :in_dim_total]
    if orig_dim == 3 and len(orig_shape) == 3:
        expanded = expanded.view(orig_shape)
    else:
        expanded = expanded.view(orig_shape)

    return expanded.to(torch.float16).to(device)


def quantize_state_dict(
    state_dict: Dict[str, torch.Tensor],
    bits: int = 4,
    group_size: int = 64,
) -> Dict[str, Any]:
    quantized = {"_metadata": {"bits": bits, "group_size": group_size}, "weights": {}, "params": {}}

    for name, param in state_dict.items():
        if param.numel() >= 131072:
            gs = 32
        elif param.numel() >= 16384:
            gs = 64
        elif param.numel() >= 2048:
            gs = 128
        else:
            gs = None

        if param.dim() == 2 and gs is not None:
            q_info = quantize_weight_with_meta(name, param, bits, gs)
            if q_info is not None:
                quantized["weights"][name] = q_info
                continue

        if param.dim() == 3 and gs is not None:
            orig_shape = param.shape
            param_2d = param.view(orig_shape[0], -1).contiguous()
            q_info = quantize_weight_with_meta(name, param_2d, bits, gs)
            if q_info is not None:
                q_info["orig_dim"] = 3
                q_info["orig_shape"] = orig_shape
                quantized["weights"][name] = q_info
                continue

        quantized["params"][name] = param.data.cpu().half().numpy()

    return quantized


def load_quantized_state_dict(
    quantized: Dict[str, Any],
    device: torch.device = torch.device("cpu"),
) -> Dict[str, torch.Tensor]:
    state_dict = {}

    for name, q_info in quantized["weights"].items():
        q_info["_device"] = device
        state_dict[name] = dequantize_weight(q_info).to(device)

    for name, np_array in quantized["params"].items():
        state_dict[name] = torch.from_numpy(np_array).to(device)

    return state_dict
