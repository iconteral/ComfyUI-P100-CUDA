@echo off
setlocal

REM Template ComfyUI launcher for Tesla P100 (Pascal sm_60, 16 GB VRAM)
REM Place in your ComfyUI root directory or set COMFY_DIR / PYTHON_EXE below.

set "COMFY_DIR=%~dp0"
set "PYTHON_EXE=python"

set "CUDA_VISIBLE_DEVICES=0"
set "CUDA_DEVICE_ORDER=PCI_BUS_ID"
set "NVIDIA_TF32_OVERRIDE=0"

REM Enable ComfyUI-P100-CUDA global acceleration (UNet + ControlNet + native sm_60 kernels + VAE autotune fix)
set "P100_HGEMM_GLOBAL=1"
set "P100_HGEMM_ATTN=1"
set "P100_VAE_NO_AUTOTUNE=1"

cd /d "%COMFY_DIR%"
"%PYTHON_EXE%" main.py ^
  --listen 127.0.0.1 --port 8188 ^
  --fp16-unet ^
  --fp32-vae ^
  --use-pytorch-cross-attention ^
  --disable-cuda-malloc ^
  --disable-async-offload ^
  --fast autotune
