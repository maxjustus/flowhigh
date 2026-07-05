import argparse
import statistics
import time

import mlx.core as mx
import torch

from flowhigh.models import FLowHigh
from flowhigh.models.bigvgan.env import AttrDict
from flowhigh.models.bigvgan.models import BigVGAN
from flowhigh.mlx import FLowHighMLX, FlowHighSRMLX
from flowhigh.mlx.convert import convert_bigvgan_state_dict, convert_flowhigh_state_dict
from flowhigh.mlx.model import BigVGANMLX, MelVocoMLX, default_bigvgan_config


def sync_torch(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def median_ms(fn, *, warmup, iterations, sync):
    for _ in range(warmup):
        fn()
    sync()
    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        fn()
        sync()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def benchmark_flowhigh(args):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(7)
    torch_model = FLowHigh(
        dim_in=args.mels,
        audio_enc_dec=None,
        dim=args.dim,
        depth=2,
        dim_head=64,
        heads=max(1, args.dim // 64),
        conv_pos_embed_kernel_size=31,
    ).to(device).eval()
    mlx_model = FLowHighMLX(
        dim_in=args.mels,
        dim=args.dim,
        depth=2,
        dim_head=64,
        heads=max(1, args.dim // 64),
        conv_pos_embed_kernel_size=31,
    )
    mlx_model.update(convert_flowhigh_state_dict(torch_model.cpu().state_dict()))
    torch_model.to(device)
    mx.eval(mlx_model.parameters())

    x_t = torch.randn(args.batch, args.frames, args.mels, device=device)
    cond_t = torch.randn(args.batch, args.frames, args.mels, device=device)
    times_t = torch.full((args.batch,), 0.5, device=device)
    x_m = mx.array(x_t.cpu().numpy())
    cond_m = mx.array(cond_t.cpu().numpy())
    times_m = mx.array(times_t.cpu().numpy())

    def torch_forward():
        with torch.no_grad():
            torch_model(x_t, times=times_t, cond=cond_t, cond_drop_prob=0.0)

    def mlx_forward():
        out = mlx_model(x_m, times=times_m, cond=cond_m)
        mx.eval(out)

    torch_ms = median_ms(
        torch_forward,
        warmup=args.warmup,
        iterations=args.iterations,
        sync=lambda: sync_torch(device),
    )
    mlx_ms = median_ms(
        mlx_forward,
        warmup=args.warmup,
        iterations=args.iterations,
        sync=lambda: mx.eval(mx.array(0)),
    )
    return device.type, torch_ms, mlx_ms


def benchmark_bigvgan(args):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg = default_bigvgan_config()
    cfg["num_mels"] = args.mels
    torch.manual_seed(8)
    torch_model = BigVGAN(AttrDict(cfg)).eval()
    torch_model.remove_weight_norm()
    mlx_model = BigVGANMLX(cfg)
    mlx_model.update(convert_bigvgan_state_dict(torch_model.state_dict()))
    torch_model.to(device)
    mx.eval(mlx_model.parameters())

    x_t = torch.randn(args.batch, args.vocoder_frames, args.mels).transpose(1, 2).to(device)
    x_m = mx.array(x_t.cpu().transpose(1, 2).numpy())

    def torch_forward():
        with torch.no_grad():
            torch_model(x_t)

    def mlx_forward():
        out = mlx_model(x_m)
        mx.eval(out)

    torch_ms = median_ms(
        torch_forward,
        warmup=args.warmup,
        iterations=args.iterations,
        sync=lambda: sync_torch(device),
    )
    mlx_ms = median_ms(
        mlx_forward,
        warmup=args.warmup,
        iterations=args.iterations,
        sync=lambda: mx.eval(mx.array(0)),
    )
    return device.type, torch_ms, mlx_ms


def benchmark_mlx_sample_path(args):
    cfg = default_bigvgan_config()
    cfg["num_mels"] = args.mels
    torch.manual_seed(9)
    torch_flowhigh = FLowHigh(
        dim_in=args.mels,
        audio_enc_dec=None,
        dim=args.dim,
        depth=2,
        dim_head=64,
        heads=max(1, args.dim // 64),
        conv_pos_embed_kernel_size=31,
    ).eval()
    torch_bigvgan = BigVGAN(AttrDict(cfg)).eval()
    torch_bigvgan.remove_weight_norm()

    vocoder = MelVocoMLX(config=cfg)
    mlx_flowhigh = FLowHighMLX(
        audio_enc_dec=vocoder,
        dim_in=args.mels,
        dim=args.dim,
        depth=2,
        dim_head=64,
        heads=max(1, args.dim // 64),
        conv_pos_embed_kernel_size=31,
    )
    mlx_flowhigh.update(convert_flowhigh_state_dict(torch_flowhigh.state_dict()))
    vocoder.vocoder.update(convert_bigvgan_state_dict(torch_bigvgan.state_dict()))
    wrapper = FlowHighSRMLX(mlx_flowhigh, ode_method="midpoint")
    mx.eval(wrapper.parameters())

    cond = mx.random.normal((args.batch, args.frames, args.mels))
    noise = mx.random.normal((args.batch, args.frames, args.mels))

    def eager():
        out = wrapper.sample(
            cond=cond,
            noise=noise,
            time_steps=1,
            decode_to_audio=True,
            cfm_method="basic_cfm",
        )
        mx.eval(out)

    eager_ms = median_ms(
        eager,
        warmup=args.warmup,
        iterations=args.iterations,
        sync=lambda: mx.eval(mx.array(0)),
    )

    wrapper.compile_sample(
        time_steps=1,
        decode_to_audio=True,
        cfm_method="basic_cfm",
    )

    def compiled():
        out = wrapper.sample(
            cond=cond,
            noise=noise,
            time_steps=1,
            decode_to_audio=True,
            cfm_method="basic_cfm",
        )
        mx.eval(out)

    compiled_ms = median_ms(
        compiled,
        warmup=args.warmup,
        iterations=args.iterations,
        sync=lambda: mx.eval(mx.array(0)),
    )
    return eager_ms, compiled_ms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dim", type=int, default=1024)
    parser.add_argument("--mels", type=int, default=256)
    parser.add_argument("--frames", type=int, default=64)
    parser.add_argument("--vocoder-frames", type=int)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()
    if args.vocoder_frames is None:
        args.vocoder_frames = args.frames

    device, torch_flowhigh_ms, mlx_flowhigh_ms = benchmark_flowhigh(args)
    print(f"flowhigh torch-{device}: {torch_flowhigh_ms:.2f} ms")
    print(f"flowhigh mlx: {mlx_flowhigh_ms:.2f} ms")
    print(f"flowhigh speedup: {torch_flowhigh_ms / mlx_flowhigh_ms:.2f}x")

    device, torch_bigvgan_ms, mlx_bigvgan_ms = benchmark_bigvgan(args)
    print(f"bigvgan torch-{device}: {torch_bigvgan_ms:.2f} ms")
    print(f"bigvgan mlx: {mlx_bigvgan_ms:.2f} ms")
    print(f"bigvgan speedup: {torch_bigvgan_ms / mlx_bigvgan_ms:.2f}x")

    torch_midpoint_ms = 2 * torch_flowhigh_ms + torch_bigvgan_ms
    mlx_midpoint_ms = 2 * mlx_flowhigh_ms + mlx_bigvgan_ms
    print(f"midpoint path torch-{device}: {torch_midpoint_ms:.2f} ms")
    print(f"midpoint path mlx: {mlx_midpoint_ms:.2f} ms")
    print(f"midpoint path speedup: {torch_midpoint_ms / mlx_midpoint_ms:.2f}x")

    eager_ms, compiled_ms = benchmark_mlx_sample_path(args)
    print(f"mlx sample+decode eager: {eager_ms:.2f} ms")
    print(f"mlx sample+decode compiled: {compiled_ms:.2f} ms")
    print(f"mlx sample+decode compile speedup: {eager_ms / compiled_ms:.2f}x")


if __name__ == "__main__":
    main()
