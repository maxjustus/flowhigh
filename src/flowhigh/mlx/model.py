from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional, Union

import librosa
import mlx.core as mx
import mlx.nn as nn
import numpy as np
import scipy.signal
from huggingface_hub import hf_hub_download


REPO_ID = "ResembleAI/FlowHigh"


def exists(value: Any) -> bool:
    return value is not None


def default(value: Any, fallback: Any) -> Any:
    return value if exists(value) else fallback


def default_flowhigh_config() -> dict[str, Any]:
    return {
        "dim_in": 256,
        "dim": 1024,
        "depth": 2,
        "heads": 16,
        "dim_head": 64,
        "ff_mult": 4,
        "conv_pos_embed_kernel_size": 31,
    }


def default_bigvgan_config() -> dict[str, Any]:
    return {
        "resblock": "1",
        "upsample_rates": [6, 5, 4, 2, 2],
        "upsample_kernel_sizes": [12, 11, 8, 4, 4],
        "upsample_initial_channel": 512,
        "resblock_kernel_sizes": [3, 7, 11],
        "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        "activation": "snakebeta",
        "snake_logscale": True,
        "num_mels": 256,
        "sampling_rate": 48000,
    }


def to_mx(value: Any, dtype: mx.Dtype = mx.float32) -> mx.array:
    if isinstance(value, mx.array):
        return value.astype(dtype)
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return mx.array(np.asarray(value), dtype=dtype)


def normalize(x: mx.array, axis: int = -1, eps: float = 1e-12) -> mx.array:
    norm = mx.sqrt(mx.sum(mx.square(x), axis=axis, keepdims=True))
    return x / mx.maximum(norm, eps)


def gelu(x: mx.array) -> mx.array:
    return nn.gelu(x)


def silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def split_last(x: mx.array, parts: int) -> list[mx.array]:
    return mx.split(x, parts, axis=-1)


def reflect_pad1d(x: mx.array, left: int, right: int) -> mx.array:
    pieces = []
    if left:
        pieces.append(x[:, 1 : left + 1][:, ::-1])
    pieces.append(x)
    if right:
        pieces.append(x[:, -right - 1 : -1][:, ::-1])
    return mx.concatenate(pieces, axis=1)


def periodic_hann(length: int) -> mx.array:
    n = mx.arange(length, dtype=mx.float32)
    return 0.5 - 0.5 * mx.cos(2 * math.pi * n / length)


def frame_signal(x: mx.array, frame_length: int, hop_length: int) -> mx.array:
    frame_count = (x.shape[1] - frame_length) // hop_length + 1
    frame_offsets = mx.arange(frame_count)[:, None] * hop_length
    sample_offsets = mx.arange(frame_length)[None, :]
    return mx.take(x, frame_offsets + sample_offsets, axis=1)


def stft_magnitude(
    audio: mx.array,
    *,
    n_fft: int,
    hop_length: int,
    win_length: int,
    reflect_pad: bool,
) -> mx.array:
    pad = int((n_fft - hop_length) / 2)
    if reflect_pad:
        audio = reflect_pad1d(audio, pad, pad)
    frames = frame_signal(audio, n_fft, hop_length)
    window = periodic_hann(win_length)
    spec = mx.fft.rfft(frames * window[None, None, :], n=n_fft, axis=-1)
    return mx.sqrt(mx.square(spec.real) + mx.square(spec.imag) + 1e-9)


def stft_complex_np(
    audio: np.ndarray,
    *,
    n_fft: int,
    hop_length: int,
    win_length: int,
    center: bool,
) -> np.ndarray:
    if center:
        audio = np.pad(audio, ((0, 0), (n_fft // 2, n_fft // 2)))
    frame_count = (audio.shape[1] - n_fft) // hop_length + 1
    offsets = np.arange(frame_count)[:, None] * hop_length + np.arange(n_fft)[None, :]
    frames = audio[:, offsets]
    window = np.hanning(win_length + 1)[:-1].astype(np.float32)
    return np.fft.rfft(frames * window[None, None, :], n=n_fft, axis=-1)


def istft_np(
    spec: np.ndarray,
    *,
    n_fft: int,
    hop_length: int,
    win_length: int,
    length: int,
    center: bool,
) -> np.ndarray:
    batch, frame_count, _ = spec.shape
    window = np.hanning(win_length + 1)[:-1].astype(np.float32)
    total_length = n_fft + hop_length * (frame_count - 1)
    audio = np.zeros((batch, total_length), dtype=np.float32)
    envelope = np.zeros(total_length, dtype=np.float32)
    frames = np.fft.irfft(spec, n=n_fft, axis=-1).astype(np.float32)
    for frame_index in range(frame_count):
        start = frame_index * hop_length
        audio[:, start : start + n_fft] += frames[:, frame_index] * window
        envelope[start : start + n_fft] += window * window
    nonzero = envelope > 1e-11
    audio[:, nonzero] /= envelope[nonzero]
    if center:
        audio = audio[:, n_fft // 2 : n_fft // 2 + length]
    return audio[:, :length]


class LearnedSinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weights = mx.random.normal((dim // 2,))

    def __call__(self, x: mx.array) -> mx.array:
        freqs = x[:, None] * self.weights[None, :] * 2 * math.pi
        return mx.concatenate((mx.sin(freqs), mx.cos(freqs)), axis=-1)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, theta: int = 50000):
        super().__init__()
        self.inv_freq = 1.0 / (
            theta ** (mx.arange(0, dim, 2, dtype=mx.float32) / dim)
        )

    def __call__(self, positions: Union[int, mx.array]) -> mx.array:
        if not isinstance(positions, mx.array):
            positions = mx.arange(positions, dtype=mx.float32)
        positions = positions.astype(self.inv_freq.dtype)
        freqs = mx.einsum("i,j->ij", positions, self.inv_freq)
        return mx.concatenate((freqs, freqs), axis=-1)


def rotate_half(x: mx.array) -> mx.array:
    x1, x2 = split_last(x, 2)
    return mx.concatenate((-x2, x1), axis=-1)


def apply_rotary_pos_emb(pos: mx.array, x: mx.array) -> mx.array:
    return x * mx.cos(pos)[None, None, :, :] + rotate_half(x) * mx.sin(pos)[
        None, None, :, :
    ]


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = dim**0.5
        self.gamma = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        return normalize(x, axis=-1) * self.scale * self.gamma


class AdaptiveRMSNorm(nn.Module):
    def __init__(self, dim: int, cond_dim: int):
        super().__init__()
        self.scale = dim**0.5
        self.to_gamma = nn.Linear(cond_dim, dim)
        self.to_beta = nn.Linear(cond_dim, dim)

    def __call__(self, x: mx.array, *, cond: mx.array) -> mx.array:
        normed = normalize(x, axis=-1) * self.scale
        gamma = self.to_gamma(cond)[:, None, :]
        beta = self.to_beta(cond)[:, None, :]
        return normed * gamma + beta


class MultiheadRMSNorm(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.scale = dim**0.5
        self.gamma = mx.ones((heads, 1, dim))

    def __call__(self, x: mx.array) -> mx.array:
        return normalize(x, axis=-1) * self.gamma[None, :, :, :] * self.scale


class FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4):
        super().__init__()
        dim_inner = int(dim * mult * 2 / 3)
        self.proj_in = nn.Linear(dim, dim_inner * 2)
        self.proj_out = nn.Linear(dim_inner, dim)

    def __call__(self, x: mx.array) -> mx.array:
        x, gate = split_last(self.proj_in(x), 2)
        return self.proj_out(gelu(gate) * x)


class Attend(nn.Module):
    def __init__(self, scale: Optional[float] = None):
        super().__init__()
        self.scale = scale

    def __call__(
        self,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        mask: Optional[mx.array] = None,
    ) -> mx.array:
        scale = default(self.scale, q.shape[-1] ** -0.5)
        sim = mx.einsum("bhid,bhjd->bhij", q, k) * scale
        if exists(mask):
            if mask.ndim != 4:
                mask = mask[:, None, None, :]
            sim = mx.where(mask, sim, mx.array(-3.4028235e38, dtype=sim.dtype))
        attn = mx.softmax(sim, axis=-1)
        return mx.einsum("bhij,bhjd->bhid", attn, v)


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        dim_head: int = 64,
        heads: int = 8,
        qk_norm: bool = False,
        qk_norm_scale: int = 10,
    ):
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        dim_inner = dim_head * heads
        self.qk_norm = qk_norm
        self.attend = Attend(qk_norm_scale if qk_norm else None)
        if qk_norm:
            self.q_norm = MultiheadRMSNorm(dim_head, heads=heads)
            self.k_norm = MultiheadRMSNorm(dim_head, heads=heads)
        self.to_qkv = nn.Linear(dim, dim_inner * 3, bias=False)
        self.to_out = nn.Linear(dim_inner, dim, bias=False)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        rotary_emb: Optional[mx.array] = None,
    ) -> mx.array:
        q, k, v = split_last(self.to_qkv(x), 3)
        b, n, _ = q.shape
        q = q.reshape(b, n, self.heads, self.dim_head).transpose(0, 2, 1, 3)
        k = k.reshape(b, n, self.heads, self.dim_head).transpose(0, 2, 1, 3)
        v = v.reshape(b, n, self.heads, self.dim_head).transpose(0, 2, 1, 3)
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if exists(rotary_emb):
            q = apply_rotary_pos_emb(rotary_emb, q)
            k = apply_rotary_pos_emb(rotary_emb, k)
        out = self.attend(q, k, v, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(b, n, self.heads * self.dim_head)
        return self.to_out(out)


class ConvPositionEmbed(nn.Module):
    def __init__(self, dim: int, *, kernel_size: int, groups: Optional[int] = None):
        super().__init__()
        groups = default(groups, dim)
        self.conv = nn.Conv1d(dim, dim, kernel_size, groups=groups, padding=kernel_size // 2)

    def __call__(self, x: mx.array, mask: Optional[mx.array] = None) -> mx.array:
        if exists(mask):
            x = mx.where(mask[:, :, None], x, mx.zeros_like(x))
        out = gelu(self.conv(x))
        if exists(mask):
            out = mx.where(mask[:, :, None], out, mx.zeros_like(out))
        return out


class TransformerLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        *,
        dim_head: int,
        heads: int,
        ff_mult: int,
        time_hidden_dim: int,
        attn_qk_norm: bool,
    ):
        super().__init__()
        self.attn_prenorm = AdaptiveRMSNorm(dim, cond_dim=time_hidden_dim)
        self.attn = Attention(
            dim=dim,
            dim_head=dim_head,
            heads=heads,
            qk_norm=attn_qk_norm,
        )
        self.ff_prenorm = AdaptiveRMSNorm(dim, cond_dim=time_hidden_dim)
        self.ff = FeedForward(dim=dim, mult=ff_mult)

    def __call__(
        self,
        x: mx.array,
        *,
        mask: Optional[mx.array],
        rotary_emb: mx.array,
        adaptive_rmsnorm_cond: mx.array,
    ) -> mx.array:
        attn_input = self.attn_prenorm(x, cond=adaptive_rmsnorm_cond)
        x = self.attn(attn_input, mask=mask, rotary_emb=rotary_emb) + x
        ff_input = self.ff_prenorm(x, cond=adaptive_rmsnorm_cond)
        return self.ff(ff_input) + x


class Transformer(nn.Module):
    def __init__(
        self,
        dim: int,
        *,
        depth: int,
        dim_head: int = 64,
        heads: int = 8,
        ff_mult: int = 4,
        adaptive_rmsnorm_cond_dim_in: int,
        attn_qk_norm: bool = False,
    ):
        super().__init__()
        self.rotary_emb = RotaryEmbedding(dim=dim_head)
        self.layers = [
            TransformerLayer(
                dim,
                dim_head=dim_head,
                heads=heads,
                ff_mult=ff_mult,
                time_hidden_dim=adaptive_rmsnorm_cond_dim_in,
                attn_qk_norm=attn_qk_norm,
            )
            for _ in range(depth)
        ]
        self.final_norm = RMSNorm(dim)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        adaptive_rmsnorm_cond: Optional[mx.array] = None,
    ) -> mx.array:
        rotary_emb = self.rotary_emb(x.shape[1])
        for layer in self.layers:
            x = layer(
                x,
                mask=mask,
                rotary_emb=rotary_emb,
                adaptive_rmsnorm_cond=adaptive_rmsnorm_cond,
            )
        return self.final_norm(x)


class FLowHighMLX(nn.Module):
    def __init__(
        self,
        *,
        audio_enc_dec: Optional["MelVocoMLX"] = None,
        dim_in: Optional[int] = None,
        dim: int = 1024,
        depth: int = 24,
        dim_head: int = 64,
        heads: int = 16,
        ff_mult: int = 4,
        time_hidden_dim: Optional[int] = None,
        conv_pos_embed_kernel_size: int = 31,
        conv_pos_embed_groups: Optional[int] = None,
        attn_qk_norm: bool = True,
        architecture: str = "transformer",
    ):
        super().__init__()
        if architecture != "transformer":
            raise ValueError("The MLX port currently supports the transformer architecture.")
        dim_in = default(dim_in, dim)
        time_hidden_dim = default(time_hidden_dim, dim)
        self.audio_enc_dec = audio_enc_dec
        self.to_embed = nn.Linear(dim_in * 2, dim)
        self.null_cond = mx.zeros((dim_in,))
        self.time_pos = LearnedSinusoidalPosEmb(dim)
        self.time_linear = nn.Linear(dim, time_hidden_dim)
        self.conv_embed = ConvPositionEmbed(
            dim=dim,
            kernel_size=conv_pos_embed_kernel_size,
            groups=conv_pos_embed_groups,
        )
        self.transformer = Transformer(
            dim=dim,
            depth=depth,
            dim_head=dim_head,
            heads=heads,
            ff_mult=ff_mult,
            adaptive_rmsnorm_cond_dim_in=time_hidden_dim,
            attn_qk_norm=attn_qk_norm,
        )
        self.to_pred = nn.Linear(dim, dim_in, bias=False)

    def forward_with_cond_scale(
        self,
        x: mx.array,
        *,
        times: mx.array,
        cond: mx.array,
        cond_scale: float = 1.0,
        cond_mask: Optional[mx.array] = None,
        self_attn_mask: Optional[mx.array] = None,
    ) -> mx.array:
        logits = self(
            x,
            times=times,
            cond=cond,
            cond_drop_prob=0.0,
            cond_mask=cond_mask,
            self_attn_mask=self_attn_mask,
        )
        if cond_scale == 1.0:
            return logits
        null_logits = self(
            x,
            times=times,
            cond=cond,
            cond_drop_prob=1.0,
            cond_mask=cond_mask,
            self_attn_mask=self_attn_mask,
        )
        return null_logits + (logits - null_logits) * cond_scale

    def __call__(
        self,
        x: mx.array,
        *,
        times: mx.array,
        self_attn_mask: Optional[mx.array] = None,
        cond_drop_prob: float = 0.0,
        cond: Optional[mx.array] = None,
        cond_mask: Optional[mx.array] = None,
    ) -> mx.array:
        if times.ndim == 0:
            times = mx.broadcast_to(times[None], (cond.shape[0],))
        if times.ndim == 1 and times.shape[0] == 1:
            times = mx.broadcast_to(times, (cond.shape[0],))
        if cond_drop_prob == 1.0:
            cond = mx.broadcast_to(self.null_cond[None, None, :], cond.shape)
        elif cond_drop_prob != 0.0:
            raise ValueError("Stochastic cond_drop_prob is not supported in MLX inference.")
        x = self.to_embed(mx.concatenate((x, cond), axis=-1))
        x = self.conv_embed(x, mask=self_attn_mask) + x
        time_emb = silu(self.time_linear(self.time_pos(times)))
        x = self.transformer(
            x,
            mask=self_attn_mask,
            adaptive_rmsnorm_cond=time_emb,
        )
        return self.to_pred(x)


def kaiser_sinc_filter1d(cutoff: float, half_width: float, kernel_size: int) -> mx.array:
    even = kernel_size % 2 == 0
    half_size = kernel_size // 2
    delta_f = 4 * half_width
    a = 2.285 * (half_size - 1) * math.pi * delta_f + 7.95
    if a > 50.0:
        beta = 0.1102 * (a - 8.7)
    elif a >= 21.0:
        beta = 0.5842 * (a - 21.0) ** 0.4 + 0.07886 * (a - 21.0)
    else:
        beta = 0.0
    window = np.kaiser(kernel_size, beta).astype(np.float32)
    if even:
        time = np.arange(-half_size, half_size, dtype=np.float32) + 0.5
    else:
        time = np.arange(kernel_size, dtype=np.float32) - half_size
    if cutoff == 0:
        filt = np.zeros_like(time)
    else:
        filt = 2 * cutoff * window * np.sinc(2 * cutoff * time)
        filt /= filt.sum()
    return mx.array(filt.reshape(1, kernel_size, 1), dtype=mx.float32)


class LowPassFilter1d(nn.Module):
    def __init__(
        self,
        cutoff: float = 0.5,
        half_width: float = 0.6,
        stride: int = 1,
        kernel_size: int = 12,
    ):
        super().__init__()
        self.kernel_size = kernel_size
        self.even = kernel_size % 2 == 0
        self.pad_left = kernel_size // 2 - int(self.even)
        self.pad_right = kernel_size // 2
        self.stride = stride
        self.filter = kaiser_sinc_filter1d(cutoff, half_width, kernel_size)

    def __call__(self, x: mx.array) -> mx.array:
        channels = x.shape[-1]
        x = mx.pad(x, ((0, 0), (self.pad_left, self.pad_right), (0, 0)), mode="edge")
        filt = mx.broadcast_to(self.filter, (channels, self.kernel_size, 1))
        return mx.conv1d(x, filt, stride=self.stride, groups=channels)


class UpSample1d(nn.Module):
    def __init__(self, ratio: int = 2, kernel_size: Optional[int] = None):
        super().__init__()
        self.ratio = ratio
        self.kernel_size = int(6 * ratio // 2) * 2 if kernel_size is None else kernel_size
        self.stride = ratio
        self.pad = self.kernel_size // ratio - 1
        self.pad_left = self.pad * self.stride + (self.kernel_size - self.stride) // 2
        self.pad_right = self.pad * self.stride + (self.kernel_size - self.stride + 1) // 2
        self.filter = kaiser_sinc_filter1d(
            cutoff=0.5 / ratio,
            half_width=0.6 / ratio,
            kernel_size=self.kernel_size,
        )

    def __call__(self, x: mx.array) -> mx.array:
        channels = x.shape[-1]
        x = mx.pad(x, ((0, 0), (self.pad, self.pad), (0, 0)), mode="edge")
        filt = mx.broadcast_to(self.filter, (channels, self.kernel_size, 1))
        x = self.ratio * mx.conv_transpose1d(
            x,
            filt,
            stride=self.stride,
            groups=channels,
        )
        return x[:, self.pad_left : -self.pad_right, :]


class DownSample1d(nn.Module):
    def __init__(self, ratio: int = 2, kernel_size: Optional[int] = None):
        super().__init__()
        kernel_size = int(6 * ratio // 2) * 2 if kernel_size is None else kernel_size
        self.lowpass = LowPassFilter1d(
            cutoff=0.5 / ratio,
            half_width=0.6 / ratio,
            stride=ratio,
            kernel_size=kernel_size,
        )

    def __call__(self, x: mx.array) -> mx.array:
        return self.lowpass(x)


class SnakeBeta(nn.Module):
    def __init__(self, channels: int, alpha_logscale: bool = False):
        super().__init__()
        self.alpha_logscale = alpha_logscale
        self.alpha = mx.zeros((channels,)) if alpha_logscale else mx.ones((channels,))
        self.beta = mx.zeros((channels,)) if alpha_logscale else mx.ones((channels,))

    def __call__(self, x: mx.array) -> mx.array:
        alpha = self.alpha[None, None, :]
        beta = self.beta[None, None, :]
        if self.alpha_logscale:
            alpha = mx.exp(alpha)
            beta = mx.exp(beta)
        return x + (1.0 / (beta + 1e-9)) * mx.square(mx.sin(x * alpha))


class Activation1d(nn.Module):
    def __init__(self, channels: int, alpha_logscale: bool):
        super().__init__()
        self.act = SnakeBeta(channels, alpha_logscale=alpha_logscale)
        self.upsample = UpSample1d(2, 12)
        self.downsample = DownSample1d(2, 12)

    def __call__(self, x: mx.array) -> mx.array:
        return self.downsample(self.act(self.upsample(x)))


class AMPBlock1(nn.Module):
    def __init__(
        self,
        config: dict[str, Any],
        channels: int,
        kernel_size: int = 3,
        dilation: Union[list[int], tuple[int, int, int]] = (1, 3, 5),
    ):
        super().__init__()
        self.convs1 = [
            nn.Conv1d(
                channels,
                channels,
                kernel_size,
                dilation=dilation[0],
                padding=get_padding(kernel_size, dilation[0]),
            ),
            nn.Conv1d(
                channels,
                channels,
                kernel_size,
                dilation=dilation[1],
                padding=get_padding(kernel_size, dilation[1]),
            ),
            nn.Conv1d(
                channels,
                channels,
                kernel_size,
                dilation=dilation[2],
                padding=get_padding(kernel_size, dilation[2]),
            ),
        ]
        self.convs2 = [
            nn.Conv1d(channels, channels, kernel_size, padding=get_padding(kernel_size, 1)),
            nn.Conv1d(channels, channels, kernel_size, padding=get_padding(kernel_size, 1)),
            nn.Conv1d(channels, channels, kernel_size, padding=get_padding(kernel_size, 1)),
        ]
        self.activations = [
            Activation1d(channels, alpha_logscale=config["snake_logscale"])
            for _ in range(6)
        ]

    def __call__(self, x: mx.array) -> mx.array:
        acts1 = self.activations[::2]
        acts2 = self.activations[1::2]
        for conv1, conv2, act1, act2 in zip(self.convs1, self.convs2, acts1, acts2):
            xt = conv1(act1(x))
            xt = conv2(act2(xt))
            x = xt + x
        return x


def get_padding(kernel_size: int, dilation: int = 1) -> int:
    return int((kernel_size * dilation - dilation) / 2)


class BigVGANMLX(nn.Module):
    def __init__(self, config: dict[str, Any]):
        super().__init__()
        if config["resblock"] != "1":
            raise ValueError("The MLX BigVGAN port currently supports resblock '1'.")
        if config["activation"] != "snakebeta":
            raise ValueError("The MLX BigVGAN port currently supports snakebeta.")
        self.config = config
        self.num_kernels = len(config["resblock_kernel_sizes"])
        self.num_upsamples = len(config["upsample_rates"])
        self.conv_pre = nn.Conv1d(
            config["num_mels"],
            config["upsample_initial_channel"],
            7,
            padding=3,
        )
        self.ups = []
        for i, (stride, kernel) in enumerate(
            zip(config["upsample_rates"], config["upsample_kernel_sizes"])
        ):
            self.ups.append(
                nn.ConvTranspose1d(
                    config["upsample_initial_channel"] // (2**i),
                    config["upsample_initial_channel"] // (2 ** (i + 1)),
                    kernel,
                    stride=stride,
                    padding=(kernel - stride) // 2,
                )
            )
        self.resblocks = []
        for i in range(len(self.ups)):
            channels = config["upsample_initial_channel"] // (2 ** (i + 1))
            for kernel, dilation in zip(
                config["resblock_kernel_sizes"],
                config["resblock_dilation_sizes"],
            ):
                self.resblocks.append(
                    AMPBlock1(config, channels, kernel_size=kernel, dilation=dilation)
                )
        self.activation_post = Activation1d(
            channels,
            alpha_logscale=config["snake_logscale"],
        )
        self.conv_post = nn.Conv1d(channels, 1, 7, padding=3)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.conv_pre(x)
        for i, up in enumerate(self.ups):
            x = up(x)
            xs = None
            for j in range(self.num_kernels):
                out = self.resblocks[i * self.num_kernels + j](x)
                xs = out if xs is None else xs + out
            x = xs / self.num_kernels
        x = self.activation_post(x)
        return mx.tanh(self.conv_post(x))


class MelVocoMLX(nn.Module):
    def __init__(
        self,
        *,
        config: Optional[dict[str, Any]] = None,
        log: bool = True,
        n_mels: int = 256,
        sampling_rate: int = 48000,
        f_max: int = 24000,
        f_min: int = 20,
        n_fft: int = 2048,
        win_length: int = 2048,
        hop_length: int = 480,
    ):
        super().__init__()
        self.log = log
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.f_max = f_max
        self.f_min = f_min
        self.win_length = win_length
        self.hop_length = hop_length
        self.sampling_rate = sampling_rate
        self.vocoder = BigVGANMLX(config or default_bigvgan_config())
        mel = librosa.filters.mel(
            sr=sampling_rate,
            n_fft=n_fft,
            n_mels=n_mels,
            fmin=f_min,
            fmax=f_max,
        )
        self.mel_basis = mx.array(mel.astype(np.float32))

    def encode(self, audio: Any) -> mx.array:
        audio = to_mx(audio)
        if audio.ndim == 1:
            audio = audio[None, :]
        if audio.ndim == 3 and audio.shape[1] == 1:
            audio = audio[:, 0, :]
        mag = stft_magnitude(
            audio,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            reflect_pad=True,
        )
        mel = mx.matmul(mag, self.mel_basis.T)
        return mx.log(mx.maximum(mel, 1e-5))

    def decode(self, mel: mx.array) -> mx.array:
        audio = self.vocoder(mel)
        return audio.transpose(0, 2, 1)


class PostProcessingMLX:
    def __init__(self, n_fft: int = 2048, hop_length: int = 480, win_length: int = 2048):
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length

    def get_cutoff_index(self, spec: np.ndarray, threshold: float = 0.99) -> int:
        energy = np.cumsum(np.sum(np.abs(np.squeeze(spec)), axis=-1), axis=0)
        cutoff = energy[-1] * threshold
        for i in range(1, energy.shape[0]):
            if energy[-i] < cutoff:
                return energy.shape[0] - i
        return 0

    def post_processing(self, pred: mx.array, src: mx.array, length: int) -> mx.array:
        pred_np = np.asarray(pred, dtype=np.float32)
        src_np = np.asarray(src, dtype=np.float32)
        spec_pred = stft_complex_np(
            pred_np,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            center=True,
        ).transpose(0, 2, 1)
        spec_src = stft_complex_np(
            src_np,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            center=True,
        ).transpose(0, 2, 1)
        cutoff = self.get_cutoff_index(spec_src)
        min_time = min(spec_pred.shape[-1], spec_src.shape[-1])
        spec = np.empty_like(spec_pred[:, :, :min_time])
        spec[:, cutoff:, :] = spec_pred[:, cutoff:, :min_time]
        spec[:, :cutoff, :] = spec_src[:, :cutoff, :min_time]
        audio = istft_np(
            spec.transpose(0, 2, 1),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            length=length,
            center=True,
        )
        max_abs = np.max(np.abs(audio))
        if max_abs > 0:
            audio = audio / max_abs * 0.99
        return mx.array(audio, dtype=mx.float32)


class FlowHighSRMLX(nn.Module):
    def __init__(
        self,
        flowhigh: FLowHighMLX,
        *,
        sigma: float = 0.0,
        cfm_method: str = "basic_cfm",
        ode_method: str = "midpoint",
        upsampling_method: str = "scipy",
    ):
        super().__init__()
        self.flowhigh = flowhigh
        self.sigma = sigma
        self.cfm_method = cfm_method
        self.ode_method = ode_method
        self.upsampling_method = upsampling_method
        self.postproc = PostProcessingMLX()
        self._compiled_sample = None
        self._compiled_sample_options = None

    def compile_sample(
        self,
        *,
        time_steps: int = 1,
        cond_scale: float = 1.0,
        std_1: Optional[float] = None,
        std_2: Optional[float] = None,
        cfm_method: Optional[str] = None,
        decode_to_audio: bool = True,
    ) -> "FlowHighSRMLX":
        cfm_method = self._resolve_cfm_method(cfm_method)
        if cfm_method == "independent_cfm_mix":
            raise ValueError("independent_cfm_mix uses data-dependent cutoff bins and cannot be compiled.")
        std_1, std_2 = self._resolve_stds(cfm_method, std_1, std_2)
        options = (
            time_steps,
            cond_scale,
            std_1,
            std_2,
            cfm_method,
            decode_to_audio,
            self.ode_method,
        )
        self._compiled_sample_options = options
        self._compiled_sample = mx.compile(
            lambda cond, noise: self._sample_impl(
                cond=cond,
                noise=noise,
                time_steps=time_steps,
                cond_scale=cond_scale,
                std_1=std_1,
                std_2=std_2,
                cfm_method=cfm_method,
                decode_to_audio=decode_to_audio,
            )
        )
        return self

    def sample(
        self,
        *,
        cond: mx.array,
        time_steps: int = 4,
        cond_scale: float = 1.0,
        std_1: Optional[float] = None,
        std_2: Optional[float] = None,
        cfm_method: Optional[str] = None,
        noise: Optional[mx.array] = None,
        decode_to_audio: bool = True,
    ) -> mx.array:
        cfm_method = self._resolve_cfm_method(cfm_method)
        if cond.ndim == 2 or (cond.ndim == 3 and cond.shape[1] == 1):
            cond = self.flowhigh.audio_enc_dec.encode(cond)
        std_1, std_2 = self._resolve_stds(cfm_method, std_1, std_2)
        noise = mx.random.normal(cond.shape) if noise is None else noise

        options = (
            time_steps,
            cond_scale,
            std_1,
            std_2,
            cfm_method,
            decode_to_audio,
            self.ode_method,
        )
        if (
            self._compiled_sample is not None
            and self._compiled_sample_options == options
        ):
            return self._compiled_sample(cond, noise)

        return self._sample_impl(
            cond=cond,
            noise=noise,
            time_steps=time_steps,
            cond_scale=cond_scale,
            std_1=std_1,
            std_2=std_2,
            cfm_method=cfm_method,
            decode_to_audio=decode_to_audio,
        )

    def _resolve_cfm_method(self, cfm_method: Optional[str]) -> str:
        return cfm_method if cfm_method in {
            "basic_cfm",
            "independent_cfm_adaptive",
            "independent_cfm_constant",
            "independent_cfm_mix",
        } else self.cfm_method

    def _resolve_stds(
        self,
        cfm_method: str,
        std_1: Optional[float],
        std_2: Optional[float],
    ) -> tuple[Optional[float], Optional[float]]:
        if cfm_method in {
            "independent_cfm_adaptive",
            "independent_cfm_constant",
            "independent_cfm_mix",
        }:
            std_1 = 1.0 if std_1 is None else std_1
            std_2 = self.sigma if std_2 is None else std_2
        return std_1, std_2

    def _sample_impl(
        self,
        *,
        cond: mx.array,
        noise: mx.array,
        time_steps: int,
        cond_scale: float,
        std_1: Optional[float],
        std_2: Optional[float],
        cfm_method: str,
        decode_to_audio: bool,
    ) -> mx.array:
        if cfm_method == "basic_cfm":
            y = noise
        elif cfm_method in {"independent_cfm_adaptive", "independent_cfm_constant"}:
            y = cond * std_1 + noise * std_2
        elif cfm_method == "independent_cfm_mix":
            cutoff_bins = self.mel_cutoff_bins(cond)
            y_low = cond * std_1 + noise * std_2
            y = self.mel_replace_ops(noise, y_low, cutoff_bins)
        else:
            raise ValueError(f"Unsupported cfm_method: {cfm_method}")

        times = np.linspace(0.0, 1.0, time_steps + 1, dtype=np.float32)
        for t0, t1 in zip(times[:-1], times[1:]):
            dt = float(t1 - t0)
            if self.ode_method == "euler":
                dy = self._ode_fn(t0, y, cond=cond, cond_scale=cond_scale)
                y = y + dt * dy
            elif self.ode_method == "midpoint":
                dy = self._ode_fn(t0, y, cond=cond, cond_scale=cond_scale)
                y_mid = y + 0.5 * dt * dy
                dy_mid = self._ode_fn(t0 + 0.5 * dt, y_mid, cond=cond, cond_scale=cond_scale)
                y = y + dt * dy_mid
            else:
                raise ValueError("ode_method must be 'euler' or 'midpoint'.")
        if not decode_to_audio:
            return y
        return self.flowhigh.audio_enc_dec.decode(y)

    def mel_cutoff_bins(self, cond: mx.array) -> list[int]:
        cond_np = np.asarray(mx.exp(cond))
        return [self.locate_cutoff_freq(sample) for sample in cond_np]

    def locate_cutoff_freq(self, mel: np.ndarray, percentile: float = 0.9995) -> int:
        energy = np.cumsum(np.sum(np.abs(mel), axis=0), axis=0)
        threshold = energy[-1] * percentile
        for i in range(1, energy.shape[0]):
            if energy[-i] < threshold:
                return energy.shape[0] - i
        return 0

    def mel_replace_ops(
        self,
        samples: mx.array,
        input: mx.array,
        cutoff_bins: list[int],
    ) -> mx.array:
        replaced = []
        for index, cutoff in enumerate(cutoff_bins):
            replaced.append(
                mx.concatenate(
                    (
                        input[index : index + 1, :, :cutoff],
                        samples[index : index + 1, :, cutoff:],
                    ),
                    axis=-1,
                )
            )
        return mx.concatenate(replaced, axis=0)

    def _ode_fn(
        self,
        t: float,
        x: mx.array,
        *,
        cond: mx.array,
        cond_scale: float,
    ) -> mx.array:
        return self.flowhigh.forward_with_cond_scale(
            x,
            times=mx.array([float(t)], dtype=mx.float32),
            cond=cond,
            cond_scale=cond_scale,
        )

    def generate(
        self,
        audio: Any,
        sr: int,
        target_sampling_rate: int = 48000,
        timestep: int = 1,
    ) -> mx.array:
        audio_np = np.asarray(audio, dtype=np.float32)
        if audio_np.ndim == 2:
            audio_np = np.squeeze(audio_np, axis=0)
        if np.max(audio_np) > 1:
            audio_np = audio_np / 32768.0
        if self.upsampling_method == "scipy":
            cond_np = scipy.signal.resample_poly(audio_np, target_sampling_rate, sr)
        elif self.upsampling_method == "librosa":
            cond_np = librosa.resample(audio_np, orig_sr=sr, target_sr=target_sampling_rate, res_type="soxr_hq")
        else:
            raise ValueError("upsampling_method must be 'scipy' or 'librosa'.")
        max_abs = np.max(np.abs(cond_np))
        if max_abs > 0:
            cond_np = cond_np / max_abs
        cond = mx.array(cond_np[None, :], dtype=mx.float32)
        hr_audio = self.sample(
            cond=cond,
            time_steps=timestep,
            cfm_method=self.cfm_method,
            std_2=1.0 if self.cfm_method == "independent_cfm_adaptive" else None,
        )
        hr_audio = hr_audio[:, 0, :]
        return self.postproc.post_processing(hr_audio, cond, cond.shape[-1])

    def load_converted_weights(self, params: dict[str, Any]) -> None:
        self.flowhigh.update(params["flowhigh"])
        self.flowhigh.audio_enc_dec.vocoder.update(params["vocoder"])
        self._compiled_sample = None
        self._compiled_sample_options = None
        mx.eval(self.parameters())

    @classmethod
    def from_local(
        cls,
        ckpt_dir: Union[str, Path],
        *,
        weights_path: Optional[Union[str, Path]] = None,
        convert_if_missing: bool = True,
    ) -> "FlowHighSRMLX":
        from .convert import convert_pretrained_to_mlx, load_mlx_npz

        ckpt_dir = Path(ckpt_dir)
        with open(ckpt_dir / "bigvgan_48khz_256band.json") as file:
            bigvgan_config = json.load(file)
        vocoder = MelVocoMLX(config=bigvgan_config)
        cfg = default_flowhigh_config()
        flowhigh = FLowHighMLX(
            audio_enc_dec=vocoder,
            dim_in=vocoder.n_mels,
            dim=cfg["dim"],
            depth=cfg["depth"],
            heads=cfg["heads"],
            dim_head=cfg["dim_head"],
            conv_pos_embed_kernel_size=cfg["conv_pos_embed_kernel_size"],
        )
        model = cls(flowhigh=flowhigh)
        weights_path = Path(weights_path) if weights_path else ckpt_dir / "flowhigh_mlx.npz"
        if weights_path.exists():
            params = load_mlx_npz(weights_path)
        elif convert_if_missing:
            params = convert_pretrained_to_mlx(ckpt_dir, output_path=weights_path)
        else:
            raise FileNotFoundError(weights_path)
        model.load_converted_weights(params)
        return model

    @classmethod
    def from_pretrained(cls, *, cache_mlx: bool = True) -> "FlowHighSRMLX":
        local_path = None
        for fpath in [
            "FLowHigh_basic_400k.json",
            "bigvgan_48khz_256band.json",
            "FLowHigh_basic_400k.pt",
            "bigvgan_48khz_256band.pt",
        ]:
            local_path = hf_hub_download(repo_id=REPO_ID, filename=fpath)
        ckpt_dir = Path(local_path).parent
        weights_path = ckpt_dir / "flowhigh_mlx.npz" if cache_mlx else None
        return cls.from_local(ckpt_dir, weights_path=weights_path)
