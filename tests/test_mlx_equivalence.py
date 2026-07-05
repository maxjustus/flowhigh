import numpy as np
import pytest
import torch
import torch.nn.functional as F
from librosa.filters import mel as librosa_mel_fn

import mlx.core as mx

from flowhigh.cfm_superresolution import ConditionalFlowMatcherWrapper
from flowhigh.models import FLowHigh
from flowhigh.models.bigvgan.env import AttrDict
from flowhigh.models.bigvgan.models import BigVGAN
from flowhigh.mlx import FLowHighMLX, FlowHighSRMLX
from flowhigh.mlx.convert import (
    convert_bigvgan_state_dict,
    convert_flowhigh_state_dict,
    load_mlx_npz,
    save_mlx_npz,
)
from flowhigh.mlx.model import BigVGANMLX, MelVocoMLX, PostProcessingMLX
from flowhigh.postprocessing import PostProcessing


def small_flowhigh_pair():
    torch.manual_seed(1)
    torch_model = FLowHigh(
        dim_in=8,
        audio_enc_dec=None,
        dim=16,
        depth=2,
        dim_head=4,
        heads=2,
        ff_mult=2,
        conv_pos_embed_kernel_size=3,
    ).eval()
    mlx_model = FLowHighMLX(
        dim_in=8,
        dim=16,
        depth=2,
        dim_head=4,
        heads=2,
        ff_mult=2,
        conv_pos_embed_kernel_size=3,
    )
    mlx_model.update(convert_flowhigh_state_dict(torch_model.state_dict()))
    mx.eval(mlx_model.parameters())
    return torch_model, mlx_model


def small_bigvgan_config():
    return {
        "resblock": "1",
        "upsample_rates": [2],
        "upsample_kernel_sizes": [4],
        "upsample_initial_channel": 8,
        "resblock_kernel_sizes": [3, 5, 7],
        "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        "activation": "snakebeta",
        "snake_logscale": True,
        "num_mels": 4,
        "sampling_rate": 48000,
    }


def max_abs(a, b):
    return np.max(np.abs(np.asarray(a) - np.asarray(b)))


def test_flowhigh_forward_matches_torch():
    torch_model, mlx_model = small_flowhigh_pair()
    torch.manual_seed(2)
    x = torch.randn(2, 7, 8)
    cond = torch.randn(2, 7, 8)
    times = torch.tensor([0.25, 0.75])

    with torch.no_grad():
        expected = torch_model(x, times=times, cond=cond, cond_drop_prob=0.0).numpy()
    actual = mlx_model(
        mx.array(x.numpy()),
        times=mx.array(times.numpy()),
        cond=mx.array(cond.numpy()),
    )
    mx.eval(actual)

    assert max_abs(expected, actual) < 5e-6


def test_flowhigh_sampler_matches_torch_midpoint():
    torch_model, mlx_model = small_flowhigh_pair()
    torch_wrapper = ConditionalFlowMatcherWrapper(
        flowhigh=torch_model,
        torchdiffeq_ode_method="midpoint",
    )
    mlx_wrapper = FlowHighSRMLX(flowhigh=mlx_model, ode_method="midpoint")
    torch.manual_seed(3)
    cond = torch.randn(2, 7, 8)
    noise = torch.randn_like(cond)
    original_randn_like = torch.randn_like

    def fake_randn_like(tensor):
        return noise.to(device=tensor.device, dtype=tensor.dtype)

    torch.randn_like = fake_randn_like
    try:
        with torch.no_grad():
            expected = torch_wrapper.sample(
                cond=cond,
                time_steps=3,
                decode_to_audio=False,
                cfm_method="basic_cfm",
            ).numpy()
    finally:
        torch.randn_like = original_randn_like

    actual = mlx_wrapper.sample(
        cond=mx.array(cond.numpy()),
        noise=mx.array(noise.numpy()),
        time_steps=3,
        decode_to_audio=False,
        cfm_method="basic_cfm",
    )
    mx.eval(actual)

    assert max_abs(expected, actual) < 5e-6


def test_flowhigh_sampler_matches_torch_independent_mix():
    torch_model, mlx_model = small_flowhigh_pair()
    torch_wrapper = ConditionalFlowMatcherWrapper(
        flowhigh=torch_model,
        sigma=0.1,
        torchdiffeq_ode_method="euler",
    )
    mlx_wrapper = FlowHighSRMLX(flowhigh=mlx_model, sigma=0.1, ode_method="euler")
    torch.manual_seed(33)
    cond = torch.rand(2, 7, 8) + 0.1
    noise = torch.randn_like(cond)
    original_randn_like = torch.randn_like

    def fake_randn_like(tensor):
        return noise.to(device=tensor.device, dtype=tensor.dtype)

    torch.randn_like = fake_randn_like
    try:
        with torch.no_grad():
            expected = torch_wrapper.sample(
                cond=cond,
                time_steps=2,
                decode_to_audio=False,
                cfm_method="independent_cfm_mix",
            ).numpy()
    finally:
        torch.randn_like = original_randn_like

    actual = mlx_wrapper.sample(
        cond=mx.array(cond.numpy()),
        noise=mx.array(noise.numpy()),
        time_steps=2,
        decode_to_audio=False,
        cfm_method="independent_cfm_mix",
    )
    mx.eval(actual)

    assert max_abs(expected, actual) < 5e-6


def test_compiled_sample_matches_eager():
    _, mlx_model = small_flowhigh_pair()
    wrapper = FlowHighSRMLX(flowhigh=mlx_model, ode_method="midpoint")
    cond = mx.random.normal((2, 7, 8))
    noise = mx.random.normal((2, 7, 8))

    expected = wrapper.sample(
        cond=cond,
        noise=noise,
        time_steps=2,
        decode_to_audio=False,
        cfm_method="basic_cfm",
    )
    wrapper.compile_sample(
        time_steps=2,
        decode_to_audio=False,
        cfm_method="basic_cfm",
    )
    actual = wrapper.sample(
        cond=cond,
        noise=noise,
        time_steps=2,
        decode_to_audio=False,
        cfm_method="basic_cfm",
    )
    mx.eval(expected, actual)

    assert max_abs(expected, actual) < 2e-6


def test_bigvgan_matches_torch():
    cfg = small_bigvgan_config()
    torch.manual_seed(4)
    torch_model = BigVGAN(AttrDict(cfg)).eval()
    torch_model.remove_weight_norm()
    mlx_model = BigVGANMLX(cfg)
    mlx_model.update(convert_bigvgan_state_dict(torch_model.state_dict()))
    mx.eval(mlx_model.parameters())
    x = torch.randn(1, 4, 6)

    with torch.no_grad():
        expected = torch_model(x).numpy()
    actual = mlx_model(mx.array(x.permute(0, 2, 1).numpy())).transpose(0, 2, 1)
    mx.eval(actual)

    assert max_abs(expected, actual) < 3e-6


def test_mel_encode_matches_torch():
    torch.manual_seed(5)
    audio = torch.randn(2, 5000) * 0.1
    n_fft = 2048
    hop = 480
    win = 2048
    sr = 48000
    n_mels = 16
    f_min = 20
    f_max = 24000
    mel_basis = torch.from_numpy(
        librosa_mel_fn(
            sr=sr,
            n_fft=n_fft,
            n_mels=n_mels,
            fmin=f_min,
            fmax=f_max,
        )
    ).float()
    window = torch.hann_window(win)
    padded = F.pad(
        audio.unsqueeze(1),
        (int((n_fft - hop) / 2), int((n_fft - hop) / 2)),
        mode="reflect",
    ).squeeze(1)
    spec = torch.stft(
        padded,
        n_fft,
        hop_length=hop,
        win_length=win,
        window=window,
        center=False,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    mag = torch.sqrt(torch.view_as_real(spec).pow(2).sum(-1) + 1e-9)
    mel = torch.matmul(mel_basis, mag)
    expected = torch.log(torch.clamp(mel, min=1e-5)).permute(0, 2, 1).numpy()

    vocoder = MelVocoMLX(
        config=small_bigvgan_config() | {"num_mels": n_mels},
        n_mels=n_mels,
        sampling_rate=sr,
        f_max=f_max,
        f_min=f_min,
        n_fft=n_fft,
        win_length=win,
        hop_length=hop,
    )
    actual = vocoder.encode(mx.array(audio.numpy()))
    mx.eval(actual)

    assert max_abs(expected, actual) < 2e-6


def test_postprocessing_matches_torch():
    torch.manual_seed(6)
    pred = torch.randn(1, 5000) * 0.1
    src = torch.randn(1, 5000) * 0.1

    with torch.no_grad():
        expected = PostProcessing("cpu").post_processing(pred, src, 5000).numpy()
    actual = PostProcessingMLX().post_processing(
        mx.array(pred.numpy()),
        mx.array(src.numpy()),
        5000,
    )
    mx.eval(actual)

    assert max_abs(expected, actual) < 2e-6


def test_converted_npz_round_trip(tmp_path):
    torch_model, mlx_model = small_flowhigh_pair()
    path = tmp_path / "weights.npz"
    save_mlx_npz(path, {"flowhigh": convert_flowhigh_state_dict(torch_model.state_dict())})
    loaded = load_mlx_npz(path)
    mlx_model.update(loaded["flowhigh"])

    x = mx.random.normal((1, 4, 8))
    cond = mx.random.normal((1, 4, 8))
    out = mlx_model(x, times=mx.array([0.5]), cond=cond)
    mx.eval(out)

    assert out.shape == (1, 4, 8)
