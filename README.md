# ComfyUI-P100-CUDA

Native Pascal (`sm_60` / **NVIDIA Tesla P100**) CUDA kernels and `HFMA2` fast paths for **ComfyUI** — covering **SDXL**, **ControlNet++ Union**, **Anima (2B / 2.9B V5)**, **MOSS-Image (5B INT8-ConvRot)**, and **Qwen-Image-2.1 (INT8-ConvRot)**.

PyTorch 2.x + ComfyUI on Tesla P100 leave over 60–80% of GP100's native FP16 (`HFMA2`, 18.7 TFLOPS) silicon idle and crash on modern INT8 quantized models:
- `F.linear` routes through `cublasGemmEx` with FP32 accumulation (~7 TFLOPS instead of 14+ TFLOPS).
- `F.scaled_dot_product_attention` cannot use FlashAttention-2 or cuDNN MHA (`sm_80+`), falling back to CUTLASS FP32 `mem_efficient` (~3.5–3.9 TFLOPS).
- ComfyUI's `supports_int8_compute()` returns `True` on `sm_60`, crashing `int8_convrot` / `w4a8` models (`torch._int_mm` requires `sm_75+`); even when emulated, `comfy_kitchen` eager Hadamard dequantization runs dense GEMMs (~7 ms/layer) and newer DiTs (`MOSSImage`, `QwenImage21`) fall back to slow FP32 because Pascal lacks `bfloat16`.
- `--fast autotune` (`cudnn.benchmark=True`) speeds up fixed-shape UNet convs, but causes **50× first-shape autotune stalls** (8–14 s per crop) inside one-shot VAE encode/decode and dynamic FaceDetailer crops.

This package compiles a lightweight native `sm_60` CUDA shared library (`p100_kernels.dll` / `.so`, **8 custom kernels**, zero external runtime dependencies) and wires it transparently into ComfyUI — **zero model changes, zero quality loss, full LoRA & ControlNet support**.

---

## Features (v2.0.0 — 8 Native `sm_60` Kernels)

| Kernel / Patch | Target | What It Does |
|---|---|---|
| `p100_flash_attn_fp16` (`D=64` BR=64/128, `D=128`) | SDXL, ControlNet, Anima, MOSS, Qwen 2.1 | Register-tiled native `__hfma2` fused FlashAttention with warp-shuffle FP32 online-softmax, zero HBM2 score matrix, zero-copy strided 4D I/O |
| `p100_dequant_int8_convrot_fht256` | MOSS-Image, Qwen-Image-2.1 (`int8_convrot`) | Single-pass Radix-4 Fast Regular Hadamard Transform (`H4^⊗4 / 16`) in SMEM — replaces dense GEMM dequantization (**12–22× faster**, FP32 `max_err = 4e-6`) |
| `p100_rmsnorm_fp16` | Anima V5, MOSS-Image, Qwen-Image-2.1 | 128-bit `float4` FP16 RMSNorm (warp-per-row for `q_norm`/`k_norm` `D=128`, block-per-row for hidden dims; **9–16× faster**) |
| `p100_fused_situ` | MOSS-Image FFN | Single-pass 128-bit fused soft-capped `SiTU` activation for FP16/FP32 (**7–9× faster**) |
| `cublasHgemm` Linear (`BaseModel` + `ControlNet`) | All FP16 UNets, DiTs, ControlNets | Routes FP16 `F.linear` through GP100 native `cublasHgemm` HFMA2 pipe; wraps both `BaseModel.apply_model` and `ControlNet.get_control` |
| `p100_add_bias_fp16` | All biased `Linear` layers | 128-bit (`float4` / 8× fp16) `__hadd2` + `__ldg` row-bias addition (bit-exact) |
| `p100_fused_geglu_fp16` | `GEGLU` feedforward blocks | Single-pass fused `Bias + Split + exact GELU + Mul` in FP32 math (LoRA-safe) |
| `p100_layernorm_fp16` & `p100_groupnorm_silu_fp16` | Transformer & ResBlock norms | 128-bit/64-bit vectorized FP16 norms with FP32 statistics (safe fallback for odd `HW`) |
| `sm_60` INT8/W4A8 + Safe FP16 DiT (`P100_FP16_DIT=1`) | MOSS-Image, Qwen-Image-2.1 | Fixes `CUBLAS_STATUS_NOT_SUPPORTED` crash on `sm_60`, bumps `QwenImage21.memory_usage_factor` to prevent 16 GB WDDM paging, and enables verified NaN-free FP16 compute |
| `P100_VAE_NO_AUTOTUNE=1` | `VAE.encode/decode` | Temporarily disables `cudnn.benchmark` inside VAE calls while keeping UNet autotune active |

---

## Measured Benchmarks (Tesla P100-PCIE-16GB, PyTorch 2.6.0+cu124)

### 1. End-to-End ComfyUI Sampling

| Workload | Before (Stock / FP32) | Full Native `sm_60` v2 | Speedup | Image Consistency |
|---|---:|---:|---:|---|
| SDXL 1024×1024 (warm) | 1.99–2.09 s/it | **1.25 s/it** | **1.60–1.67×** | 0 NaN |
| SDXL 1216×832 + ControlNet++ Union | 3.00–3.38 s/it | **1.84–2.03 s/it** | **1.5–1.8×** | `lumaCorr = 0.9289` |
| SDXL 1824×1248 Hires | 6.25–6.53 s/it | **3.48 s/it** | **1.80–1.88×** | 0 NaN |
| Anima 2B 1216×832 (`D=128`) | 5.85 s/it | **3.77 s/it** | **1.55×** | 0 NaN |
| Fn-Moment Anima 2.9B V5 1024×1536 (40L) | 9.64 s/it (v1) | **8.57–8.97 s/it** (v2 + RMSNorm) | **+10–12%** over v1 | 0 NaN |
| **MOSS-Image SFT 5B** (`896×1280`, `int8_convrot`) | 20.61 s/it (FP32) | **10.57 s/it** (24 steps = 4m13s) | **1.95×** | **`lumaCorr = 0.9785`**, 0 NaN |
| **Qwen-Image-2.1** (`896×1280`, `int8_convrot`) | 25.90 s/it (FP32; 782 s/it WDDM before VRAM fix) | **13.48 s/it** (24 steps = 5m23s) | **1.92×** (**58×** vs WDDM) | **`lumaCorr = 0.9492`**, 0 NaN |
| Detailer FP32 VAE encode + decode | 8.3s + 14.3s = **22.6s** | **0.5–1.1s** | **~25×** | Bit-exact |

### 2. Kernel-Level Microbenchmarks (Real ComfyUI Layouts, B=2 CFG)

| Kernel / Shape | Stock PyTorch / Eager | Native `sm_60` | Speedup | Max Abs Error |
|---|---:|---:|---:|---:|
| `FHT-256` INT8-ConvRot (`3072×3072` → FP16) | 6.99 ms | **0.31 ms** | **22.4×** | 0.00195 (`4e-6` FP32) |
| `FHT-256` INT8-ConvRot (`9216×3072` → FP32) | 7.69 ms | **0.63 ms** | **12.2×** | 0.000004 |
| `RMSNorm` q/k (`110400×128`) | 2.496 ms | **0.153 ms** | **16.28×** | 0.0078 |
| `RMSNorm` hidden (`9200×3072`) | 2.657 ms | **0.296 ms** | **8.98×** | 0.0078 |
| Fused MOSS `SiTU` FP16 (`4600×16384 → 8192`) | 4.04 ms | **0.46 ms** | **8.8×** | 0.0156 |
| FlashAttn SDXL 1216×832 L1 self (`S=3952, D=64`) | 25.83 ms | **10.52 ms** | **2.46×** | 0.0026 |
| FlashAttn SDXL 1824×1248 L1 self (`S=8892, D=64`) | 86.10 ms | **40.95 ms** | **2.10×** (9.9 TF) | 0.0013 |
| FlashAttn Anima 1216×832 (`S=3952, D=128`) | 51.48 ms | **31.73 ms** | **1.62×** | 0.0022 |
| Fused `Bias + GEGLU` (`4446×10240 → 5120`) | 1.430 ms | **0.260 ms** | **5.51×** | < 0.016 |
| `BiasAdd` (`4446×10240`) | 0.645 ms | **0.351 ms** | **1.84×** | 0.0000 |
| `LayerNorm` (`17784×640`) | 0.245 ms | **0.102 ms** | **2.40×** | 0.0039 |
| `GroupNorm` (`2×320×228×156`) | 1.204 ms | **0.369 ms** | **3.26×** | 0.0078 |

---

## Quick Start

### 1. Clone into ComfyUI `custom_nodes`

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/iconteral/ComfyUI-P100-CUDA.git
```

### 2. Compile the Native `sm_60` Kernels (takes ~10 seconds)

Requires **CUDA Toolkit 12.x (`nvcc`)** (plus Visual Studio C++ Build Tools on Windows).

- **Windows**:
  ```bat
  ComfyUI-P100-CUDA\scripts\build_windows.bat
  ```
- **Linux**:
  ```bash
  bash ComfyUI-P100-CUDA/scripts/build_linux.sh
  ```

*(Optional)* Verify accuracy & benchmark all 8 kernels directly on your P100:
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
[INFO] [P100-HGEMM] sm_60 INT8 compat enabled (emulated dequantize; fp16_dit=['MOSSImage', 'QwenImage21']; QwenImage21 mem_factor=14.0).
[INFO] [P100-HGEMM] Loaded native sm_60 CUDA kernels (.../p100_kernels.dll).
[INFO] [P100-HGEMM] Enabled native sm_60 Radix-4 FHT-256 INT8-ConvRot dequantizer.
[INFO] [P100-HGEMM] Enabled native sm_60 fused MOSS SiTU activation.
[INFO] [P100-HGEMM] Global BaseModel.apply_model + ControlNet.get_control patch enabled (..., native_cuda=True, rmsnorm=True, vae_no_autotune=True).
```

Alternatively, without `P100_HGEMM_GLOBAL=1`, insert the **`P100 FP16 HGEMM Patch (2x HFMA2)`** node (`advanced/p100`) between your model loader and `KSampler`.

---

## Environment Variables

| Variable | Default | Description |
|---|---:|---|
| `P100_HGEMM_GLOBAL` | `0` | Set to `1` to enable global acceleration for all UNets, DiTs, ControlNets, INT8-ConvRot, RMSNorm, GEGLU, SiTU, and VAE |
| `P100_HGEMM_ATTN` | `1` | Enable native `sm_60` FlashAttention fast path |
| `P100_FP16_DIT` | `1` | Enable verified NaN-free FP16 compute for `MOSSImage` and `QwenImage21` on `sm_60` (set `0` to keep FP32) |
| `P100_VAE_NO_AUTOTUNE` | `1` | Disable `cudnn.benchmark` inside VAE encode/decode (eliminates 50× first-shape stalls) |
| `P100_HGEMM_MIN_M` | `64` | Minimum flattened `M` for `cublasHgemm` Linear dispatch |
| `P100_HGEMM_MAX_K` | `0` | Maximum `K` for `cublasHgemm` (`0` = unlimited) |
| `P100_HGEMM_ATTN_MIN_HEAD_DIM` | `96` | Fallback `cublasHgemmStridedBatched` head-dim gate when native DLL is absent |

---

## Hardware Notes & Limits

- **Scope**: Active **only** on CUDA Compute Capability `6.0` (`sm_60` / GP100). On all other GPUs, the plugin stays completely inactive.
- **FP32 VAE recommended on P100**: Keep `--fp32-vae`. On Pascal `sm_60`, FP32 VAE convs are slightly faster than FP16 and avoid NaN/black-image overflow; with `P100_VAE_NO_AUTOTUNE=1`, a 1024×1024 decode takes < 0.7 s.
- **Cooling**: Tesla P100 is a passively cooled 250 W datacenter card. Sustained loads above ~80 °C throttle the core clock from 1328 MHz down toward ~950 MHz (15–35% slowdown). Adequate chassis/shroud airflow is essential for long batches.

---

## 中文说明

专为 **Tesla P100 (`sm_60`)** 打造的 ComfyUI 原生 CUDA 加速插件（v2.0.0，内置 8 个 `sm_60` 原生核）：
- 全面支持 **SDXL / ControlNet++ Union / Anima 2B & 2.9B V5 / MOSS-Image 5B / Qwen-Image-2.1**；
- 修复 `sm_60` 跑 `int8_convrot` / `w4a8` 模型调用 `torch._int_mm` 崩溃问题，并用单趟 Radix-4 **FHT-256 快速哈达玛变换 CUDA 核**实现 **12–22×** 权重量化反旋转加速；
- 实测零溢出安全启用 MOSS-Image 与 Qwen-Image-2.1 原生 FP16 推理，端到端采样直接提速 **1.92–1.95×**（亮度相关性 `0.95–0.98`，0 NaN），同时消除精修 VAE 22 秒卡顿与 16 GB WDDM 分页卡死。

1. 克隆到 `ComfyUI/custom_nodes/ComfyUI-P100-CUDA`
2. 运行 `scripts\build_windows.bat`（或 Linux 下 `bash scripts/build_linux.sh`）编译 `p100_kernels`（需 CUDA Toolkit 12.x）
3. 启动 ComfyUI 前设置 `P100_HGEMM_GLOBAL=1`，配合 `--fp16-unet --fp32-vae --use-pytorch-cross-attention --fast autotune` 使用

---

## License

MIT — see [LICENSE](LICENSE).
