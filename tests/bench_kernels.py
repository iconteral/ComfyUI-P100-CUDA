#!/usr/bin/env python3
"""Standalone numerical verification and microbenchmark for ComfyUI-P100-CUDA.

Requires only PyTorch + compiled p100_kernels.{dll,so} on a Tesla P100 (sm_60).
Usage: python tests/bench_kernels.py
"""
import os
import sys
import time

import torch
import torch.nn.functional as F

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_DIR)
import p100_hgemm as H  # noqa: E402


def bench(fn, warmup=3, iters=12):
    for _ in range(warmup):
        out = fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0, out


def main():
    assert torch.cuda.is_available(), "CUDA device required"
    cc = torch.cuda.get_device_capability(0)
    print(f"Device : {torch.cuda.get_device_name(0)} (sm_{cc[0]}{cc[1]})")
    print(f"PyTorch: {torch.__version__} (CUDA {torch.version.cuda})")
    assert H._init_cublas(), "cuBLAS HFMA2 init failed (requires sm_60)"
    assert H._init_kernels(), "p100_kernels binary not found — run scripts/build_windows.bat or build_linux.sh first"

    lin = H._make_hgemm_linear(min_m=64, max_k=0)
    sdpa = H._make_hgemm_sdpa()
    ln = H._make_p100_layernorm()
    gn = H._make_p100_groupnorm()
    stream = torch.cuda.current_stream(0).cuda_stream

    # 1. Native __hfma2 FlashAttention (real ComfyUI non-contiguous [B, S, H, D].transpose(1, 2) layout)
    print("\n=== 1. Native sm_60 __hfma2 FlashAttention vs PyTorch mem_efficient ===")
    print(f"{'shape':36s} | {'stock_ms':>8s} | {'p100_ms':>8s} | {'speedup':>7s} | {'TFLOPS':>6s} | {'max_err':>7s}")
    attn_cases = [
        ("SDXL 1216x832  L2 self  (S=988,D=64)", 2, 20,  988,  988,  64),
        ("SDXL 1216x832  L1 self  (S=3952,D=64)", 2, 10, 3952, 3952,  64),
        ("SDXL 1216x832  L2 cross (Sk=154,D=64)", 2, 20,  988,  154,  64),
        ("SDXL 1824x1248 L2 self  (S=2223,D=64)", 2, 20, 2223, 2223,  64),
        ("SDXL 1824x1248 L1 self  (S=8892,D=64)", 2, 10, 8892, 8892,  64),
        ("Anima 1216x832 B=2 CFG  (S=3952,D=128)", 2, 16, 3952, 3952, 128),
    ]
    for label, B, Hh, Sq, Sk, D in attn_cases:
        torch.manual_seed(0)
        q = torch.randn(B, Sq, Hh, D, device="cuda", dtype=torch.float16).transpose(1, 2)
        k = torch.randn(B, Sk, Hh, D, device="cuda", dtype=torch.float16).transpose(1, 2)
        v = torch.randn(B, Sk, Hh, D, device="cuda", dtype=torch.float16).transpose(1, 2)
        ts, ref = bench(lambda: F.scaled_dot_product_attention(q, k, v), warmup=2, iters=6)
        tp, out = bench(lambda: sdpa(q, k, v), warmup=2, iters=6)
        err = (out.float() - ref.float()).abs().max().item()
        nan = int(torch.isnan(out).sum() + torch.isinf(out).sum())
        assert nan == 0, f"NaN/Inf in {label}"
        assert err < 0.02, f"High error {err} in {label}"
        tf = 4 * B * Hh * Sq * Sk * D / (tp * 1e-3) / 1e12
        print(f"{label:36s} | {ts:7.2f}  | {tp:7.2f}  | {ts/tp:6.2f}x | {tf:6.2f} | {err:7.4f}")

    # 2. cublasHgemm Linear + vectorized BiasAdd
    print("\n=== 2. cublasHgemm Linear + Vectorized BiasAdd ===")
    for label, M, K, N in [("SDXL L2 FF up (1976x1280->10240)", 1976, 1280, 10240),
                           ("SDXL L1 FF up (7904x640->5120)", 7904, 640, 5120)]:
        x = torch.randn(M, K, device="cuda", dtype=torch.float16)
        w = torch.randn(N, K, device="cuda", dtype=torch.float16)
        b = torch.randn(N, device="cuda", dtype=torch.float16)
        ts, ref = bench(lambda: F.linear(x, w, b))
        tp, out = bench(lambda: lin(x, w, b))
        err = (out.float() - ref.float()).abs().max().item()
        assert torch.isfinite(out).all(), f"Non-finite in {label}"
        print(f"{label:36s} | stock={ts:5.2f}ms | p100={tp:5.2f}ms ({ts/tp:.2f}x) | max_err={err:.4f}")

    # 3. Fused Bias + GEGLU, LayerNorm, GroupNorm
    print("\n=== 3. Fused GEGLU, LayerNorm, GroupNorm ===")
    x = torch.randn(4446, 10240, device="cuda", dtype=torch.float16)
    b = torch.randn(10240, device="cuda", dtype=torch.float16)
    o = torch.empty(4446, 5120, device="cuda", dtype=torch.float16)
    ts, ref = bench(lambda: (lambda u, g: u * F.gelu(g))(*(x + b).chunk(2, dim=-1)))
    tp, _ = bench(lambda: H._KERNELS.p100_fused_geglu_fp16(x.data_ptr(), b.data_ptr(), o.data_ptr(), 4446, 5120, stream))
    assert torch.isfinite(o).all()
    print(f"{'Bias+GEGLU (4446x10240->5120)':36s} | stock={ts:5.3f}ms | p100={tp:5.3f}ms ({ts/tp:.2f}x) | max_err={(ref.float()-o.float()).abs().max().item():.4f}")

    xl = torch.randn(4446, 1280, device="cuda", dtype=torch.float16)
    wl = torch.randn(1280, device="cuda", dtype=torch.float16)
    bl = torch.randn(1280, device="cuda", dtype=torch.float16)
    ts, ref = bench(lambda: F.layer_norm(xl, (1280,), wl, bl, 1e-5))
    tp, out = bench(lambda: ln(xl, (1280,), wl, bl, 1e-5))
    assert (ref.float() - out.float()).abs().max().item() < 0.01
    print(f"{'LayerNorm (4446x1280)':36s} | stock={ts:5.3f}ms | p100={tp:5.3f}ms ({ts/tp:.2f}x) | max_err={(ref.float()-out.float()).abs().max().item():.4f}")

    xg = torch.randn(2, 640, 76, 52, device="cuda", dtype=torch.float16)
    wg = torch.randn(640, device="cuda", dtype=torch.float16)
    bg = torch.randn(640, device="cuda", dtype=torch.float16)
    ts, ref = bench(lambda: F.group_norm(xg, 32, wg, bg, 1e-5))
    tp, out = bench(lambda: gn(xg, 32, wg, bg, 1e-5))
    assert (ref.float() - out.float()).abs().max().item() < 0.01
    print(f"{'GroupNorm (2,640,76,52)':36s} | stock={ts:5.3f}ms | p100={tp:5.3f}ms ({ts/tp:.2f}x) | max_err={(ref.float()-out.float()).abs().max().item():.4f}")

    # 4. v2 DiT kernels: RMSNorm, Fused SiTU, Radix-4 FHT-256 INT8-ConvRot dequantizer
    print("\n=== 4. DiT Kernels (RMSNorm, Fused SiTU, Radix-4 FHT-256 INT8-ConvRot) ===")
    rms = H._make_p100_rmsnorm()
    if rms is not None and hasattr(F, "rms_norm"):
        for label, M, N in [("RMSNorm q/k (110400x128)", 110400, 128), ("RMSNorm hidden (9200x3072)", 9200, 3072)]:
            xr = torch.randn(M, N, device="cuda", dtype=torch.float16)
            wr = torch.randn(N, device="cuda", dtype=torch.float16)
            ts, ref = bench(lambda: F.rms_norm(xr, (N,), wr, 1e-6))
            tp, out = bench(lambda: rms(xr, (N,), wr, 1e-6))
            err = (ref.float() - out.float()).abs().max().item()
            assert err < 0.02, f"RMSNorm error {err}"
            print(f"{label:36s} | stock={ts:5.3f}ms | p100={tp:5.3f}ms ({ts/tp:.2f}x) | max_err={err:.4f}")

    xs = torch.randn(4600, 16384, device="cuda", dtype=torch.float16)
    os_out = torch.empty(4600, 8192, device="cuda", dtype=torch.float16)
    def ref_situ():
        h, g = xs.chunk(2, dim=-1)
        return (4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g)) * (25.0 * torch.tanh(h / 25.0))
    ts, ref = bench(ref_situ, warmup=2, iters=6)
    tp, _ = bench(lambda: H._KERNELS.p100_fused_situ(xs.data_ptr(), os_out.data_ptr(), 4600, 8192, 1, stream))
    err = (ref.float() - os_out.float()).abs().max().item()
    assert torch.isfinite(os_out).all() and err < 0.05
    print(f"{'MOSS SiTU FP16 (4600x16384->8192)':36s} | stock={ts:5.2f}ms | p100={tp:5.2f}ms ({ts/tp:.2f}x) | max_err={err:.4f}")

    # Verify Radix-4 Regular Hadamard FHT-256 against exact H4^kron4 / 16
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], device="cuda", dtype=torch.float32)
    h256 = torch.kron(torch.kron(torch.kron(h4, h4), h4), h4) / 16.0
    q8 = torch.randint(-127, 127, (3072, 3072), device="cuda", dtype=torch.int8)
    sc = torch.tensor([0.0137], device="cuda", dtype=torch.float32)
    ts, ref_dq = bench(lambda: (q8.float() * sc).reshape(3072, 12, 256).matmul(h256.T).reshape(3072, 3072).half(), warmup=2, iters=6)
    out_dq = torch.empty((3072, 3072), device="cuda", dtype=torch.float16)
    tp, _ = bench(lambda: H._KERNELS.p100_dequant_int8_convrot_fht256(q8.data_ptr(), sc.data_ptr(), out_dq.data_ptr(), 3072, 3072, 0, 1, stream))
    err = (ref_dq.float() - out_dq.float()).abs().max().item()
    assert torch.isfinite(out_dq).all() and err < 0.01
    print(f"{'FHT-256 INT8-ConvRot (3072x3072)':36s} | stock={ts:5.2f}ms | p100={tp:5.2f}ms ({ts/tp:.2f}x) | max_err={err:.5f}")

    print("\nALL CHECKS PASSED.")


if __name__ == "__main__":
    main()
