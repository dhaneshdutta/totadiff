import json
import os
import struct
import torch
import numpy as np
from typing import Dict, Any

from .config import TotaDiffConfig
from .architecture import SimpleDiffusionAttentionNetwork
from .quantize import quantize_state_dict, dequantize_weight


TOTA_MAGIC = 0x544F5441
TOTA_VERSION = 1


def export_to_tota(
    model: SimpleDiffusionAttentionNetwork,
    out_path: str,
    bits: int = 4,
    group_size: int = 64,
):
    config = model.config
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    state_dict = model.state_dict()
    quantized = quantize_state_dict(state_dict, bits=bits, group_size=group_size)

    cfg_json = json.dumps({
        "vocab_size": config.vocab_size,
        "d_model": config.d_model,
        "attn_dim": config.attn_dim,
        "num_heads": config.num_heads,
        "num_kv_heads": config.num_kv_heads,
        "num_layers": config.num_layers,
        "max_seq_len": config.max_seq_len,
        "max_completion_len": config.max_completion_len,
        "pad_token_id": config.pad_token_id,
        "mask_token_id": config.mask_token_id,
        "bos_token_id": config.bos_token_id,
        "eos_token_id": config.eos_token_id,
        "cursor_token_id": config.cursor_token_id,
        "rope_theta": config.rope_theta,
        "mlp_type": getattr(config, "mlp_type", "swiglu"),
        "intermediate_dim": getattr(config, "intermediate_dim", None),
        "use_hadamard_mlp": config.use_hadamard_mlp,
        "hadamard_dim": config.hadamard_dim,
        "engram_layers": list(config.engram_layers),
        "engram_orders": list(config.engram_orders),
        "engram_heads": config.engram_heads,
        "engram_slots": config.engram_slots,
        "engram_sub_dim": config.engram_sub_dim,
        "mhc_lanes": config.mhc_lanes,
        "time_embed_dim": config.time_embed_dim,
        "num_diffusion_steps": config.num_diffusion_steps,
        "noise_schedule": config.noise_schedule,
        "min_mask_len": config.min_mask_len,
        "max_mask_len": config.max_mask_len,
        "confidence_threshold": config.confidence_threshold,
        "confidence_loss_weight": getattr(config, "confidence_loss_weight", 0.25),
        "early_stop_threshold": getattr(config, "early_stop_threshold", 0.95),
        "fim_prefix_id": getattr(config, "fim_prefix_id", 5),
        "fim_suffix_id": getattr(config, "fim_suffix_id", 6),
        "fim_middle_id": getattr(config, "fim_middle_id", 7),
    }).encode("utf-8")

    with open(out_path, "wb") as f:
        # tota binary header
        f.write(struct.pack("<I", TOTA_MAGIC))
        f.write(struct.pack("<H", TOTA_VERSION))
        f.write(struct.pack("<H", 1))
        f.write(struct.pack("<I", len(quantized["weights"]) + len(quantized["params"])))

        f.write(struct.pack("<I", len(cfg_json)))
        f.write(cfg_json)

        f.write(struct.pack("<I", len(quantized["weights"])))
        for name, q in quantized["weights"].items():
            name_bytes = name.encode("utf-8")
            f.write(struct.pack("<H", len(name_bytes)))
            f.write(name_bytes)
            f.write(struct.pack("<B", q["bits"]))
            f.write(struct.pack("<H", q["group_size"]))
            orig_dim = q.get("orig_dim", 2)
            orig_shape = list(q.get("orig_shape", q["shape"]))
            f.write(struct.pack("<B", orig_dim))
            f.write(struct.pack("<B", len(orig_shape)))
            for s in orig_shape:
                f.write(struct.pack("<I", s))
            indices = q["indices"]
            scales = q["scales"]
            f.write(struct.pack("<I", len(indices)))
            f.write(indices)
            f.write(struct.pack("<I", len(scales)))
            f.write(scales)

        f.write(struct.pack("<I", len(quantized["params"])))
        for name, np_array in quantized["params"].items():
            name_bytes = name.encode("utf-8")
            f.write(struct.pack("<H", len(name_bytes)))
            f.write(name_bytes)
            arr = np_array.astype(np.float16) if np_array.dtype != np.float16 else np_array
            f.write(struct.pack("<B", len(arr.shape)))
            for s in arr.shape:
                f.write(struct.pack("<I", s))
            f.write(struct.pack("<B", 1))
            data_bytes = arr.tobytes()
            f.write(struct.pack("<I", len(data_bytes)))
            f.write(data_bytes)

    return out_path


def load_tota_checkpoint(path: str, device: torch.device = torch.device("cpu")) -> Dict[str, Any]:
    with open(path, "rb") as f:
        magic = struct.unpack("<I", f.read(4))[0]
        if magic != TOTA_MAGIC:
            raise ValueError(f"invalid magic: 0x{magic:08X}")
        version = struct.unpack("<H", f.read(2))[0]
        flags = struct.unpack("<H", f.read(2))[0]
        total_tensors = struct.unpack("<I", f.read(4))[0]

        cfg_len = struct.unpack("<I", f.read(4))[0]
        cfg_json = json.loads(f.read(cfg_len).decode("utf-8"))
        config = TotaDiffConfig(**cfg_json)

        quantized = {"weights": {}, "params": {}}
        state_dict = {}

        n_quant = struct.unpack("<I", f.read(4))[0]
        for _ in range(n_quant):
            name_len = struct.unpack("<H", f.read(2))[0]
            name = f.read(name_len).decode("utf-8")
            bits = struct.unpack("<B", f.read(1))[0]
            group_size = struct.unpack("<H", f.read(2))[0]
            orig_dim = struct.unpack("<B", f.read(1))[0]
            n_shape = struct.unpack("<B", f.read(1))[0]
            orig_shape = tuple(struct.unpack("<I", f.read(4))[0] for _ in range(n_shape))
            idx_len = struct.unpack("<I", f.read(4))[0]
            indices_bytes = f.read(idx_len)
            sc_len = struct.unpack("<I", f.read(4))[0]
            scales_bytes = f.read(sc_len)

            if orig_dim == 3 and len(orig_shape) == 3:
                flat_shape = (orig_shape[0], orig_shape[1] * orig_shape[2])
            else:
                flat_shape = orig_shape

            quantized["weights"][name] = {
                "indices": indices_bytes,
                "scales": scales_bytes,
                "bits": bits,
                "group_size": group_size,
                "orig_dim": orig_dim,
                "orig_shape": orig_shape,
                "shape": flat_shape,
            }

        n_unquant = struct.unpack("<I", f.read(4))[0]
        for _ in range(n_unquant):
            name_len = struct.unpack("<H", f.read(2))[0]
            name = f.read(name_len).decode("utf-8")
            n_dims = struct.unpack("<B", f.read(1))[0]
            shape = tuple(struct.unpack("<I", f.read(4))[0] for _ in range(n_dims))
            dtype_code = struct.unpack("<B", f.read(1))[0]
            data_len = struct.unpack("<I", f.read(4))[0]
            data_bytes = f.read(data_len)
            arr = np.frombuffer(data_bytes, dtype=np.float16).reshape(shape)
            quantized["params"][name] = arr

    for name, q_dict in quantized["weights"].items():
        q_dict["_device"] = device
        state_dict[name] = dequantize_weight(q_dict).to(device)

    for name, np_array in quantized["params"].items():
        state_dict[name] = torch.from_numpy(np_array.copy()).to(device)

    return {
        "config": config,
        "model_state_dict": state_dict,
        "quantized": quantized,
    }


def export_to_onnx(
    model: SimpleDiffusionAttentionNetwork,
    out_path: str,
    opset_version: int = 17,
) -> str:
    try:
        import onnx
    except ImportError:
        raise ImportError("install onnx first")

    model.eval()
    device = next(model.parameters()).device
    dummy_input_ids = torch.randint(0, model.config.vocab_size, (1, 32), dtype=torch.long, device=device)
    dummy_timesteps = torch.tensor([0.5], dtype=torch.float32, device=device)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.onnx.export(
        model,
        (dummy_input_ids, dummy_timesteps),
        out_path,
        input_names=["input_ids", "timesteps"],
        output_names=["logits", "confidence"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "timesteps": {0: "batch_size"},
            "logits": {0: "batch_size", 1: "sequence_length"},
            "confidence": {0: "batch_size", 1: "sequence_length"},
        },
        opset_version=opset_version,
        do_constant_folding=True,
    )
    return out_path
