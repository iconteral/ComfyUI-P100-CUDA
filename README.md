# ComfyUI-P100-CUDA

Native Pascal (`sm_60` / **NVIDIA Tesla P100**) CUDA kernels and `HFMA2` fast paths for **ComfyUI**.

PyTorch 2.x on Tesla P100 leaves over 60% of the GPU's native FP16 (`HFMA2`, 18.7 TFLOPS) silicon idle:
- `F.linear` routes through `cublasGemmEx` with FP32 accumulation (~7 TFLOPS instead of 14+ TFLOPS).
- `F.scaled_dot_product_attention` cannot use FlashAttention-2 or cuDNN MHA (`sm_80+`), falling back to CUTLASS FP32 `mem_efficient` (~3.5–3.9 TFLOPS).
- `--fast autotune` (`cudnn.benchmark=True`) speeds up fixed-shape UNet convs, but causes **50× first-shape autotune stalls** (8–14 s per crop) inside one-shot VAE encode/decode and dynamic FaceDetailer crops.

This package compiles a lightweight native `sm_60` CUDA shared library (`p100_kernels.dll` / `.so`) and wires it transparently into ComfyUI — **zero model changes, zero quality loss, full LoRA & ControlNet support**.

---

## Features

| Kernel / Patch | Target | What It Does |
|---|---|---|
| `p100_flash_attn_fp16` (`D=64` BR=64/128, `D=128`) | SDXL, ControlNet, Anima / DiT | Register-tiled native `__hfma2` fused FlashAttention with warp-shuffle FP32 online-softmax, zero HBM2 score matrix, zero-copy strided 4D I/O |
| `cublasHgemm` Linear (`BaseModel` + `ControlNet`) | UNet & ControlNet encoders | Routes FP16 `F.linear` through GP100 native `cublasHgemm` HFMA2 pipe; wraps both `BaseModel.apply_model` and `ControlNet.get_control` |
| `p100_add_bias_fp16` | All biased `Linear` layers | 128-bit (`float4` / 8× fp16) `__hadd2` + `__ldg` row-bias addition (bit-exact) |
| `p100_fused_geglu_fp16` | `GEGLU` feedforward blocks | Single-pass fused `Bias + Split + exact GELU + Mul` in FP32 math (LoRA-safe) |
| `p100_layernorm_fp16` & `p100_groupnorm_silu_fp16` | Transformer & ResBlock norms | 128-bit/64-bit vectorized FP16 norms with FP32 statistics (safe fallback for odd `HW`) |
| `P100_VAE_NO_AUTOTUNE=1` | `VAE.encode/decode` | Temporarily disables `cudnn.benchmark` inside VAE calls while keeping UNet autotune active |

---

## Measured Benchmarks (Tesla P100-PCIE-16GB, PyTorch 2.6.0+cu124)

### 1. End-to-End ComfyUI Sampling

| Workload | Stock ComfyUI | `cublasHgemm` Only | Full Native `sm_60` CUDA | Speedup |
|---|---:|---:|---:|---:|
| SDXL 1024×1024 (warm) | 1.99–2.09 s/it | 1.41 s/it | **1.25 s/it** | **1.60–1.67×** |
| SDXL 1216×832 + ControlNet++ Union (OpenPose) | 3.00–3.38 s/it | 2.14–2.16 s/it | **1.84–2.03 s/it** | **1.5–1.8×** |
| SDXL 1824×1248 Hires | 6.25–6.53 s/it | 4.06 s/it | **3.48 s/it** | **1.80–1.88×** |
| Anima DiT 1216×832 (`D=128`) | 5.85 s/it | — | **3.77 s/it** | **1.55×** |
| Detailer FP32 VAE encode + decode | 8.3s + 14.3s = **22.6s** | — | **0.5–1.1s** | **~25×** |

### 2. Kernel-Level Microbenchmarks (Real ComfyUI Non-Contiguous Layout, B=2 CFG)

| Kernel / Shape | Stock PyTorch | Native `sm_60` | Speedup | Max Abs Error |
|---|---:|---:|---:|---:|
| FlashAttn SDXL 1216×832 L2 self (`S=988, D=64`) | 3.44 ms | **1.63 ms** | **2.11×** | 0.0035 |
| FlashAttn SDXL 1216×832 L1 self (`S=3952, D=64`) | 25.83 ms | **10.52 ms** | **2.46×** | 0.0026 |
| FlashAttn SDXL 1216×832 L2 cross (`Sk=154, D=64`) | 0.50 ms | **0.27 ms** | **1.83×** | 0.0088 |
| FlashAttn SDXL 1824×1248 L2 self (`S=2223, D=64`) | 12.63 ms | **5.75 ms** | **2.20×** | 0.0021 |
| FlashAttn SDXL 1824×1248 L1 self (`S=8892, D=64`) | 86.10 ms | **40.95 ms** | **2.10×** (9.9 TF) | 0.0013 |
| FlashAttn Anima 1216×832 (`S=3952, D=128`) | 51.48 ms | **31.73 ms** | **1.62×** | 0.0022 |
| `BiasAdd` (`4446×10240`) | 0.645 ms | **0.351 ms** | **1.84×** | 0.0000 |
| Fused `Bias + GEGLU` (`4446×10240 → 5120`) | 1.430 ms | **0.260 ms** | **5.51×** | < 0.016 |
| `LayerNorm` (`17784×640`) | 0.245 ms | **0.102 ms** | **2.40×** | 0.0039 |
| `GroupNorm` (`2×320×228×156`) | 1.204 ms | **0.369 ms** | **3.26×** | 0.0078 |

End-to-end SDXL + OpenPose 1824×1248 image consistency vs stock PyTorch SDPA (same seed): `lumaCorr = 0.9289`, `0 NaNs`.

---

## Quick Start

### 1. Clone into ComfyUI `custom_nodes`

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/iconteral/ComfyUI-P100-CUDA.git
```

### 2. Compile the Native `sm_60` Kernels (takes ~5 seconds)

Requires **CUDA Toolkit 12.x (`nvcc`)** (plus Visual Studio C++ Build Tools on Windows).

- **Windows**:
  ```bat
  ComfyUI-P100-CUDA\scripts\build_windows.bat
  ```
- **Linux**:
  ```bash
  bash ComfyUI-P100-CUDA/scripts/build_linux.sh
  ```

*(Optional)* Verify accuracy & benchmark directly on your P100:
```bash
python ComfyUI-P100-CUDA/tests/bench_kernels.py
```

### 3. Launch ComfyUI with Global Mode Enabled

Set `P100_HGEMM_GLOBAL=1` before starting ComfyUI (see `scripts/run_comfyui_p100.bat`):

```bat
set "NVIDIA_TF32_OVERRIDE=0"
set "P100_HGEMM_GLOBAL=1"
set "P100_HGEMM_ATTN=1"
python main.py --fp16-unet --fp32-vae --use-pytorch-cross-attention --disable-cuda-malloc --disable-async-offload --fast autotune
```

On startup, confirm the log prints:
```text
[INFO] [P100-HGEMM] Loaded native sm_60 CUDA kernels (.../p100_kernels.dll).
[INFO] [P100-HGEMM] Global BaseModel.apply_model + ControlNet.get_control patch enabled (..., native_cuda=True, vae_no_autotune=True).
```

Alternatively, without `P100_HGEMM_GLOBAL=1`, insert the **`P100 FP16 HGEMM Patch (2x HFMA2)`** node (`advanced/p100`) between your model loader and `KSampler`.

---

## Environment Variables

| Variable | Default | Description |
|---|---:|---|
| `P100_HGEMM_GLOBAL` | `0` | Set to `1` to enable global acceleration for all UNets, DiTs, ControlNets, GEGLU, and VAE |
| `P100_HGEMM_ATTN` | `1` | Enable native `sm_60` FlashAttention fast path |
| `P100_VAE_NO_AUTOTUNE` | `1` | Disable `cudnn.benchmark` inside VAE encode/decode (eliminates 50× first-shape stalls) |
| `P100_HGEMM_MIN_M` | `64` | Minimum flattened `M` for `cublasHgemm` Linear dispatch |
| `P100_HGEMM_MAX_K` | `0` | Maximum `K` for `cublasHgemm` (`0` = unlimited) |
| `P100_HGEMM_ATTN_MIN_HEAD_DIM` | `96` | Fallback `cublasHgemmStridedBatched` head-dim gate when native DLL is absent |

---

## Hardware Notes & Limits

- **Scope**: Active **only** on CUDA Compute Capability `6.0` (`sm_60` / GP100). On all other GPUs, the plugin stays completely inactive.
- **FP32 VAE recommended on P100**: Keep `--fp32-vae`. On Pascal `sm_60`, FP32 VAE convs are actually slightly faster than FP16 and avoid NaN/black-image overflow; with `P100_VAE_NO_AUTOTUNE=1`, a 1024×1024 decode takes < 0.7 s.
- **Cooling**: Tesla P100 is a passively cooled 250 W datacenter card. Sustained loads above ~80 °C throttle the core clock from 1328 MHz down toward ~950 MHz (15–35% slowdown). Adequate chassis/shroud airflow is essential for long batches.

---

## 中文说明

专为 **Tesla P100 (`sm_60`)** 打造的 ComfyUI 原生 CUDA 加速插件，利用 GP100 原生 FP16 `HFMA2`（18.7 TFLOPS）与片上融合核，在**不改模型、无画质损失**的前提下，将 SDXL / ControlNet / Anima 推理速度提升 **1.55×–1.88×**，并将精修阶段的 VAE 编解码卡顿从 22 秒压缩至 1 秒以内。

1. 克隆到 `ComfyUI/custom_nodes/ComfyUI-P100-CUDA`
2. 运行 `scripts\build_windows.bat`（或 Linux 下 `bash scripts/build_linux.sh`）编译 `p100_kernels`（需 CUDA Toolkit 12.x）
3. 启动 ComfyUI 前设置 `P100_HGEMM_GLOBAL=1`，配合 `--fp16-unet --fp32-vae --use-pytorch-cross-attention --fast autotune` 使用

---

## License

MIT — see [LICENSE](LICENSE).
