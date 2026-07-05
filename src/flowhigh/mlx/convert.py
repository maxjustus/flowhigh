from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Union

import mlx.core as mx
import numpy as np


def _mx_array(value: Any) -> mx.array:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return mx.array(np.asarray(value, dtype=np.float32))


def _linear(value: Any) -> mx.array:
    return _mx_array(value)


def _conv1d(value: Any) -> mx.array:
    # PyTorch: out, in/groups, kernel. MLX: out, kernel, in/groups.
    return _mx_array(value).transpose(0, 2, 1)


def _conv_transpose1d(value: Any) -> mx.array:
    # PyTorch: in, out/groups, kernel. MLX: out, kernel, in/groups.
    return _mx_array(value).transpose(1, 2, 0)


def convert_flowhigh_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
    if any(key.startswith("flowhigh.") for key in state_dict):
        state_dict = {
            key.removeprefix("flowhigh."): value
            for key, value in state_dict.items()
            if key.startswith("flowhigh.")
        }

    params: dict[str, Any] = {
        "time_pos": {"weights": _mx_array(state_dict["sinu_pos_emb.0.weights"])},
        "time_linear": {
            "weight": _linear(state_dict["sinu_pos_emb.1.weight"]),
            "bias": _mx_array(state_dict["sinu_pos_emb.1.bias"]),
        },
        "to_embed": {
            "weight": _linear(state_dict["to_embed.weight"]),
            "bias": _mx_array(state_dict["to_embed.bias"]),
        },
        "null_cond": _mx_array(state_dict["null_cond"]),
        "conv_embed": {
            "conv": {
                "weight": _conv1d(state_dict["conv_embed.dw_conv1d.0.weight"]),
                "bias": _mx_array(state_dict["conv_embed.dw_conv1d.0.bias"]),
            }
        },
        "transformer": {
            "rotary_emb": {
                "inv_freq": _mx_array(state_dict["transformer.rotary_emb.inv_freq"])
            },
            "layers": [],
            "final_norm": {
                "gamma": _mx_array(state_dict["transformer.final_norm.gamma"])
            },
        },
        "to_pred": {
            "weight": _linear(state_dict["to_pred.weight"]),
        },
    }

    layer_index = 0
    while f"transformer.layers.{layer_index}.2.to_gamma.weight" in state_dict:
        prefix = f"transformer.layers.{layer_index}"
        params["transformer"]["layers"].append(
            {
                "attn_prenorm": _adaptive_rmsnorm(state_dict, f"{prefix}.2"),
                "attn": {
                    "q_norm": {
                        "gamma": _mx_array(state_dict[f"{prefix}.3.q_norm.gamma"])
                    },
                    "k_norm": {
                        "gamma": _mx_array(state_dict[f"{prefix}.3.k_norm.gamma"])
                    },
                    "to_qkv": {
                        "weight": _linear(state_dict[f"{prefix}.3.to_qkv.weight"])
                    },
                    "to_out": {
                        "weight": _linear(state_dict[f"{prefix}.3.to_out.weight"])
                    },
                },
                "ff_prenorm": _adaptive_rmsnorm(state_dict, f"{prefix}.4"),
                "ff": {
                    "proj_in": {
                        "weight": _linear(state_dict[f"{prefix}.5.0.weight"]),
                        "bias": _mx_array(state_dict[f"{prefix}.5.0.bias"]),
                    },
                    "proj_out": {
                        "weight": _linear(state_dict[f"{prefix}.5.3.weight"]),
                        "bias": _mx_array(state_dict[f"{prefix}.5.3.bias"]),
                    },
                },
            }
        )
        layer_index += 1

    return params


def _adaptive_rmsnorm(state_dict: dict[str, Any], prefix: str) -> dict[str, Any]:
    return {
        "to_gamma": {
            "weight": _linear(state_dict[f"{prefix}.to_gamma.weight"]),
            "bias": _mx_array(state_dict[f"{prefix}.to_gamma.bias"]),
        },
        "to_beta": {
            "weight": _linear(state_dict[f"{prefix}.to_beta.weight"]),
            "bias": _mx_array(state_dict[f"{prefix}.to_beta.bias"]),
        },
    }


def convert_bigvgan_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
    params: dict[str, Any] = {
        "conv_pre": {
            "weight": _conv1d(state_dict["conv_pre.weight"]),
            "bias": _mx_array(state_dict["conv_pre.bias"]),
        },
        "ups": [],
        "resblocks": [],
        "activation_post": _activation_params(state_dict, "activation_post"),
        "conv_post": {
            "weight": _conv1d(state_dict["conv_post.weight"]),
            "bias": _mx_array(state_dict["conv_post.bias"]),
        },
    }

    up_index = 0
    while f"ups.{up_index}.0.weight" in state_dict:
        params["ups"].append(
            {
                "weight": _conv_transpose1d(state_dict[f"ups.{up_index}.0.weight"]),
                "bias": _mx_array(state_dict[f"ups.{up_index}.0.bias"]),
            }
        )
        up_index += 1

    block_index = 0
    while f"resblocks.{block_index}.convs1.0.weight" in state_dict:
        block: dict[str, Any] = {
            "convs1": [],
            "convs2": [],
            "activations": [],
        }
        for conv_index in range(3):
            block["convs1"].append(
                {
                    "weight": _conv1d(
                        state_dict[f"resblocks.{block_index}.convs1.{conv_index}.weight"]
                    ),
                    "bias": _mx_array(
                        state_dict[f"resblocks.{block_index}.convs1.{conv_index}.bias"]
                    ),
                }
            )
            block["convs2"].append(
                {
                    "weight": _conv1d(
                        state_dict[f"resblocks.{block_index}.convs2.{conv_index}.weight"]
                    ),
                    "bias": _mx_array(
                        state_dict[f"resblocks.{block_index}.convs2.{conv_index}.bias"]
                    ),
                }
            )
        for act_index in range(6):
            block["activations"].append(
                _activation_params(state_dict, f"resblocks.{block_index}.activations.{act_index}")
            )
        params["resblocks"].append(block)
        block_index += 1

    return params


def _activation_params(state_dict: dict[str, Any], prefix: str) -> dict[str, Any]:
    params = {"act": {"alpha": _mx_array(state_dict[f"{prefix}.act.alpha"])}}
    beta_key = f"{prefix}.act.beta"
    if beta_key in state_dict:
        params["act"]["beta"] = _mx_array(state_dict[beta_key])
    return params


def flatten_params(params: dict[str, Any], prefix: str = "") -> dict[str, mx.array]:
    flat: dict[str, mx.array] = {}
    for key, value in params.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flat.update(flatten_params(value, name))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                flat.update(flatten_params(item, f"{name}.{index}"))
        else:
            flat[name] = value
    return flat


def unflatten_params(flat: dict[str, mx.array]) -> dict[str, Any]:
    root: dict[str, Any] = {}
    for key, value in flat.items():
        parts = key.split(".")
        node: Any = root
        for index, part in enumerate(parts[:-1]):
            next_part = parts[index + 1]
            if part.isdigit():
                part_index = int(part)
                while len(node) <= part_index:
                    node.append([] if next_part.isdigit() else {})
                if isinstance(node[part_index], list) and not next_part.isdigit():
                    node[part_index] = {}
                node = node[part_index]
            else:
                if part not in node:
                    node[part] = [] if next_part.isdigit() else {}
                node = node[part]
        last = parts[-1]
        if last.isdigit():
            last_index = int(last)
            while len(node) <= last_index:
                node.append(None)
            node[last_index] = value
        else:
            node[last] = value
    return root


def load_mlx_npz(path: Union[str, Path]) -> dict[str, Any]:
    return unflatten_params(dict(mx.load(str(path))))


def save_mlx_npz(path: Union[str, Path], params: dict[str, Any]) -> None:
    mx.savez(str(path), **flatten_params(params))


def convert_pretrained_to_mlx(
    ckpt_dir: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    from .model import default_bigvgan_config, default_flowhigh_config

    try:
        import torch
    except ImportError as exc:
        raise ImportError("Converting PyTorch checkpoints requires torch.") from exc

    from flowhigh.models import FLowHigh
    from flowhigh.models.bigvgan.env import AttrDict
    from flowhigh.models.bigvgan.models import BigVGAN

    ckpt_dir = Path(ckpt_dir)
    with open(ckpt_dir / "bigvgan_48khz_256band.json") as file:
        bigvgan_config = AttrDict(json.load(file))
    vocoder = BigVGAN(bigvgan_config)
    vocoder_checkpoint = torch.load(
        ckpt_dir / "bigvgan_48khz_256band.pt",
        map_location="cpu",
        weights_only=False,
    )
    vocoder.load_state_dict(vocoder_checkpoint["generator"])
    vocoder.remove_weight_norm()

    flowhigh = FLowHigh(
        dim_in=default_flowhigh_config()["dim_in"],
        audio_enc_dec=None,
        depth=default_flowhigh_config()["depth"],
        dim=default_flowhigh_config()["dim"],
        heads=default_flowhigh_config()["heads"],
        dim_head=default_flowhigh_config()["dim_head"],
    )
    checkpoint = torch.load(
        ckpt_dir / "FLowHigh_basic_400k.pt",
        map_location="cpu",
        weights_only=False,
    )
    flowhigh.load_state_dict(
        {
            key.removeprefix("flowhigh."): value
            for key, value in checkpoint["model"].items()
            if key.startswith("flowhigh.")
        },
        strict=False,
    )

    params = {
        "flowhigh": convert_flowhigh_state_dict(flowhigh.state_dict()),
        "vocoder": convert_bigvgan_state_dict(vocoder.state_dict()),
        "meta": {
            "flowhigh_dim": mx.array(default_flowhigh_config()["dim"]),
            "bigvgan_sampling_rate": mx.array(default_bigvgan_config()["sampling_rate"]),
        },
    }

    if output_path is not None:
        save_mlx_npz(output_path, params)

    return params
