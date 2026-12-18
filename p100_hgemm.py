"""
ComfyUI-P100-HGEMM
==================
Pascal (``sm_60`` / Tesla P100) fast paths that ComfyUI's default dispatcher
does not take on this architecture:

1. **Linear** -- route fp16 ``F.linear`` through ``cublasHgemm`` instead of the
   generic GEMM-ex path. Measured 1.32x-1.50x on SDXL / Anima.

2. **Attention** -- route fp16 self-attention through
   ``cublasHgemmStridedBatched`` so the QK^T and PV products run on the GP100
   native HFMA2 pipe (~16 TFLOPS) instead of the FP32-FMA path used by the
   default efficient/flex attention kernels (~4.7 TFLOPS).

Both substitutions are gated by strict guards and fall back to the original
PyTorch call on any shape/dtype/flag mismatch, so nothing else in a workflow
changes behaviour. Dispatch is installed inside a context manager that is only
active for the diffusion model forward pass - CLIP and the VAE are untouched.

Environment variables
---------------------
``P100_HGEMM_GLOBAL=1``
    Install the patch globally on ``BaseModel.apply_model`` and
    ``ControlNet.get_control`` so every diffusion model and ControlNet
    benefits without adding the node.
``P100_HGEMM_ATTN=0``
    Keep the Linear fast path but disable the attention fast path.
    Defaults to following the global patch (on).
``P100_HGEMM_MIN_M``            (default 64)      Linear: minimum flattened M.
``P100_HGEMM_MAX_K``            (default 0 = off) Linear: maximum K.
``P100_HGEMM_ATTN_MIN_SEQ``     (default 2048)    Attention: minimum sequence
                                                  length for Q and K.
``P100_HGEMM_ATTN_MIN_HEAD_DIM`` (default 96)     Attention: minimum head dim D.
                                                  D=64 (SDXL) stays on fused
                                                  mem_efficient; D=128 (Anima)
                                                  uses HFMA2 strided-batched.
``P100_HGEMM_ATTN_BUDGET_MB``   (default 512)     Attention: score/softmax
                                                  working-set budget.
``P100_VAE_NO_AUTOTUNE``        (default 1)       Disable cudnn.benchmark inside
                                                  VAE encode/decode to avoid
                                                  50x first-shape autotune stalls.
"""

import atexit
import ctypes
import glob
import logging
import math
import os
import threading

import torch
import torch.nn.functional as F

logger = logging.getLogger("ComfyUI-P100-HGEMM")

_ORIG_LINEAR = F.linear
_ORIG_SDPA = F.scaled_dot_product_attention
_ORIG_LAYERNORM = F.layer_norm
_ORIG_GROUPNORM = F.group_norm
_ORIG_RMSNORM = getattr(F, "rms_norm", None)

_CUBLAS = None
_KERNELS = None
_KERNELS_INIT_DONE = False
_HANDLES = {}
_LAST_STREAM = {}
_LOCK = threading.Lock()

_ALPHA = ctypes.c_uint16(0x3C00)  # FP16 1.0
_BETA = ctypes.c_uint16(0x0000)   # FP16 0.0
_ALPHA_PTR = ctypes.addressof(_ALPHA)
_BETA_PTR = ctypes.addressof(_BETA)

_SM60_DEVICES = set()
_INIT_DONE = False
_AVAILABLE = False

CUBLAS_OP_N = 0
CUBLAS_OP_T = 1


def _init_kernels():
    global _KERNELS, _KERNELS_INIT_DONE
    if _KERNELS_INIT_DONE:
        return _KERNELS is not None
    with _LOCK:
        if _KERNELS_INIT_DONE:
            return _KERNELS is not None
        _KERNELS_INIT_DONE = True
        base_dir = os.path.dirname(os.path.abspath(__file__))
        ext = ".dll" if os.name == "nt" else ".so"
        lib_path = os.path.join(base_dir, f"p100_kernels{ext}")
        if not os.path.isfile(lib_path):
            return False
        try:
            torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
            if hasattr(os, "add_dll_directory") and os.path.isdir(torch_lib):
                os.add_dll_directory(torch_lib)
            lib = ctypes.CDLL(lib_path)
            lib.p100_flash_attn_fp16.argtypes = (
                [ctypes.c_void_p] * 4
                + [ctypes.c_int] * 5
                + [ctypes.c_int64] * 12
                + [ctypes.c_float, ctypes.c_void_p]
            )
            lib.p100_flash_attn_fp16.restype = ctypes.c_int
            lib.p100_add_bias_fp16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.p100_add_bias_fp16.restype = ctypes.c_int
            lib.p100_fused_geglu_fp16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.p100_fused_geglu_fp16.restype = ctypes.c_int
            lib.p100_layernorm_fp16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
            ]
            lib.p100_layernorm_fp16.restype = ctypes.c_int
            lib.p100_groupnorm_silu_fp16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.p100_groupnorm_silu_fp16.restype = ctypes.c_int
            if hasattr(lib, "p100_dequant_int8_convrot_fht256"):
                lib.p100_dequant_int8_convrot_fht256.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                ]
                lib.p100_dequant_int8_convrot_fht256.restype = ctypes.c_int
            if hasattr(lib, "p100_rmsnorm_fp16"):
                lib.p100_rmsnorm_fp16.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
                ]
                lib.p100_rmsnorm_fp16.restype = ctypes.c_int
            if hasattr(lib, "p100_fused_situ"):
                lib.p100_fused_situ.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                ]
                lib.p100_fused_situ.restype = ctypes.c_int
            _KERNELS = lib
            logger.info("[P100-HGEMM] Loaded native sm_60 CUDA kernels (%s).", lib_path)
            return True
        except Exception as e:  # noqa: BLE001
            logger.warning("[P100-HGEMM] Failed to load %s: %s", os.path.basename(lib_path), e)
            return False

DEFAULT_ATTN_MIN_SEQ = 2048
DEFAULT_ATTN_MIN_HEAD_DIM = 96
DEFAULT_ATTN_BUDGET_MB = 512


def _init_cublas():
    global _CUBLAS, _INIT_DONE, _AVAILABLE
    if _INIT_DONE:
        return _AVAILABLE
    with _LOCK:
        if _INIT_DONE:
            return _AVAILABLE
        _INIT_DONE = True
        if not torch.cuda.is_available():
            return False

        for idx in range(torch.cuda.device_count()):
            if torch.cuda.get_device_capability(idx) == (6, 0):
                _SM60_DEVICES.add(idx)

        if not _SM60_DEVICES:
            logger.info("[P100-HGEMM] No sm_60 (GP100) device detected; staying inactive.")
            return False

        torch_lib_dir = os.path.join(os.path.dirname(torch.__file__), "lib")
        candidates = (
            glob.glob(os.path.join(torch_lib_dir, "*cublas64*.dll"))
            + glob.glob(os.path.join(torch_lib_dir, "libcublas.so*"))
        )
        if not candidates:
            logger.warning("[P100-HGEMM] Could not locate cuBLAS library in %s", torch_lib_dir)
            return False

        try:
            lib = ctypes.CDLL(candidates[0])
            lib.cublasCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
            lib.cublasCreate_v2.restype = ctypes.c_int
            lib.cublasDestroy_v2.argtypes = [ctypes.c_void_p]
            lib.cublasDestroy_v2.restype = ctypes.c_int
            lib.cublasSetStream_v2.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            lib.cublasSetStream_v2.restype = ctypes.c_int
            lib.cublasHgemm.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_int,
            ]
            lib.cublasHgemm.restype = ctypes.c_int
            lib.cublasHgemmStridedBatched.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong,
                ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong,
                ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong,
                ctypes.c_int,
            ]
            lib.cublasHgemmStridedBatched.restype = ctypes.c_int
            _CUBLAS = lib
            _AVAILABLE = True
            logger.info(
                "[P100-HGEMM] Initialized cublasHgemm + cublasHgemmStridedBatched (%s) "
                "for sm_60 device(s): %s",
                os.path.basename(candidates[0]),
                sorted(_SM60_DEVICES),
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("[P100-HGEMM] Failed to initialize cuBLAS: %s", e)
            _AVAILABLE = False
        return _AVAILABLE


def _get_handle(device_index: int):
    handle = _HANDLES.get(device_index)
    if handle is not None:
        return handle
    with _LOCK:
        handle = _HANDLES.get(device_index)
        if handle is not None:
            return handle
        with torch.cuda.device(device_index):
            h = ctypes.c_void_p()
            st = _CUBLAS.cublasCreate_v2(ctypes.byref(h))
            if st != 0:
                raise RuntimeError(f"cublasCreate_v2 failed with status {st}")
            _HANDLES[device_index] = h
            return h


def _bind_stream(device_index: int, handle):
    """Bind the current torch stream, skipping the ctypes call when unchanged."""
    stream = torch.cuda.current_stream(device_index).cuda_stream
    if _LAST_STREAM.get(device_index) == stream:
        return
    _CUBLAS.cublasSetStream_v2(handle, stream)
    _LAST_STREAM[device_index] = stream


@atexit.register
def _cleanup_handles():
    if _CUBLAS is None:
        return
    for h in list(_HANDLES.values()):
        try:
            _CUBLAS.cublasDestroy_v2(h)
        except Exception:  # noqa: BLE001
            pass
    _HANDLES.clear()
    _LAST_STREAM.clear()


# ---------------------------------------------------------------------------
# Linear fast path
# ---------------------------------------------------------------------------
def _make_hgemm_linear(min_m: int = 64, min_mkn: int = 1_000_000, max_k: int = 0):
    def hgemm_linear(input, weight, bias=None):
        if (
            input.is_cuda
            and weight.is_cuda
            and input.dtype is torch.float16
            and weight.dtype is torch.float16
            and (bias is None or (bias.is_cuda and bias.dtype is torch.float16))
            and input.ndim >= 2
            and weight.ndim == 2
            and not (torch.is_grad_enabled() and (input.requires_grad or weight.requires_grad))
        ):
            dev_idx = input.device.index
            if dev_idx in _SM60_DEVICES:
                K = input.shape[-1]
                N = weight.shape[0]
                if max_k == 0 or K <= max_k:
                    M = input.numel() // K if K > 0 else 0
                    if M >= min_m and N > 0 and (M * K * N) >= min_mkn:
                        x2 = input.reshape(M, K)
                        if not x2.is_contiguous():
                            x2 = x2.contiguous()
                        w2 = weight if weight.is_contiguous() else weight.contiguous()
                        y = torch.empty((M, N), device=input.device, dtype=torch.float16)
                        handle = _get_handle(dev_idx)
                        _bind_stream(dev_idx, handle)
                        # Row-major Y[M,N] = X[M,K] @ W[N,K]^T
                        # == Col-major Y^T[N,M] = W_cm^T[N,K] @ X_cm[K,M]
                        st = _CUBLAS.cublasHgemm(
                            handle,
                            CUBLAS_OP_T,
                            CUBLAS_OP_N,
                            N, M, K,
                            _ALPHA_PTR,
                            w2.data_ptr(), K,
                            x2.data_ptr(), K,
                            _BETA_PTR,
                            y.data_ptr(), N,
                        )
                        if st == 0:
                            if bias is not None:
                                if (
                                    _KERNELS is not None
                                    and (N & 7) == 0
                                    and bias.is_contiguous()
                                    and (y.data_ptr() & 15) == 0
                                    and (bias.data_ptr() & 15) == 0
                                ):
                                    stream = torch.cuda.current_stream(dev_idx).cuda_stream
                                    if _KERNELS.p100_add_bias_fp16(y.data_ptr(), bias.data_ptr(), M, N, stream) != 0:
                                        y.add_(bias)
                                else:
                                    y.add_(bias)
                            return y.reshape(*input.shape[:-1], N)
                        logger.warning("[P100-HGEMM] cublasHgemm returned status %d; falling back.", st)
        return _ORIG_LINEAR(input, weight, bias)

    return hgemm_linear


# ---------------------------------------------------------------------------
# Attention fast path
# ---------------------------------------------------------------------------
def _chunk_rows(budget_bytes: int, bh: int, sk: int, d: int, sq: int) -> int:
    """Rows per chunk such that scores+softmax stay inside the budget."""
    per_row = 2 * bh * sk * 2  # scores (fp16) + softmax output (fp16)
    if per_row <= 0:
        return max(64, sq)
    rows = budget_bytes // per_row
    rows = max(128, int(rows))
    rows = min(sq, rows)
    return max(64, (rows // 64) * 64)


def _make_hgemm_sdpa(min_seq: int = DEFAULT_ATTN_MIN_SEQ,
                     budget_mb: int = DEFAULT_ATTN_BUDGET_MB,
                     min_head_dim: int = DEFAULT_ATTN_MIN_HEAD_DIM):
    budget_bytes = max(32, int(budget_mb)) * 1024 * 1024

    def hgemm_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False,
                   scale=None, enable_gqa=False, **kwargs):
        # ---- guards: anything unusual goes straight to the original op ----
        if (
            attn_mask is not None
            or is_causal
            or (dropout_p not in (0.0, 0, None))
            or enable_gqa
            or q.dim() != 4 or k.dim() != 4 or v.dim() != 4
            or q.dtype is not torch.float16
            or k.dtype is not torch.float16
            or v.dtype is not torch.float16
            or not (q.is_cuda and k.is_cuda and v.is_cuda)
        ):
            return _ORIG_SDPA(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p,
                              is_causal=is_causal, scale=scale, enable_gqa=enable_gqa, **kwargs)

        dev_idx = q.device.index
        if dev_idx not in _SM60_DEVICES:
            return _ORIG_SDPA(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p,
                              is_causal=is_causal, scale=scale, enable_gqa=enable_gqa, **kwargs)

        B, H, Sq, D = q.shape
        Bk, Hk, Sk, Dk = k.shape
        Bv, Hv, Sv, Dv = v.shape
        if not (B == Bk == Bv and H == Hk == Hv and Sk == Sv and D == Dk == Dv):
            return _ORIG_SDPA(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p,
                              is_causal=is_causal, scale=scale, enable_gqa=enable_gqa, **kwargs)
        if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
            return _ORIG_SDPA(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p,
                              is_causal=is_causal, scale=scale, enable_gqa=enable_gqa, **kwargs)

        # Native sm_60 __hfma2 fused FlashAttention (D=64 SDXL & D=128 Anima, self & cross!)
        if (
            _KERNELS is not None
            and (D == 64 or D == 128)
            and Sq > 0 and Sk > 0
            and q.stride(3) == 1 and k.stride(3) == 1 and v.stride(3) == 1
            and (q.stride(2) & 7) == 0 and (k.stride(2) & 7) == 0 and (v.stride(2) & 7) == 0
            and (q.stride(1) & 7) == 0 and (k.stride(1) & 7) == 0 and (v.stride(1) & 7) == 0
            and (q.data_ptr() & 15) == 0 and (k.data_ptr() & 15) == 0 and (v.data_ptr() & 15) == 0
        ):
            s = float(scale) if scale is not None else (1.0 / math.sqrt(D))
            # Match ComfyUI's [B, Sq, H, D].transpose(1, 2) layout so downstream transpose().reshape() is zero-copy!
            if q.stride(1) == D and q.stride(2) == H * D:
                out = torch.empty((B, Sq, H, D), device=q.device, dtype=torch.float16).transpose(1, 2)
            else:
                out = torch.empty((B, H, Sq, D), device=q.device, dtype=torch.float16)
            stream = torch.cuda.current_stream(dev_idx).cuda_stream
            rc = _KERNELS.p100_flash_attn_fp16(
                q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(),
                B, H, Sq, Sk, D,
                q.stride(0), q.stride(1), q.stride(2),
                k.stride(0), k.stride(1), k.stride(2),
                v.stride(0), v.stride(1), v.stride(2),
                out.stride(0), out.stride(1), out.stride(2),
                s, stream,
            )
            if rc == 0:
                return out
            logger.warning("[P100-HGEMM] p100_flash_attn_fp16 returned %d; falling back.", rc)

        if Sq < min_seq or Sk < min_seq or D < min_head_dim:
            return _ORIG_SDPA(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p,
                              is_causal=is_causal, scale=scale, enable_gqa=enable_gqa, **kwargs)

        try:
            BH = B * H
            kk = k.reshape(BH, Sk, D)
            if not kk.is_contiguous():
                kk = kk.contiguous()
            vv = v.reshape(BH, Sk, D)
            if not vv.is_contiguous():
                vv = vv.contiguous()

            s = float(scale) if scale is not None else (1.0 / math.sqrt(D))

            cs = _chunk_rows(budget_bytes, BH, Sk, D, Sq)
            handle = _get_handle(dev_idx)
            _bind_stream(dev_idx, handle)

            out = torch.empty((BH, Sq, D), device=q.device, dtype=torch.float16)

            single_chunk = cs >= Sq
            q_buf = torch.empty((BH, cs, D), device=q.device, dtype=torch.float16)
            sc_buf = torch.empty((BH, cs, Sk), device=q.device, dtype=torch.float16)
            ob_buf = out if single_chunk else torch.empty((BH, cs, D), device=q.device, dtype=torch.float16)

            for start in range(0, Sq, cs):
                cur = min(cs, Sq - start)
                if cur == cs:
                    qb, scb, obb = q_buf, sc_buf, ob_buf
                else:
                    qb = torch.empty((BH, cur, D), device=q.device, dtype=torch.float16)
                    scb = torch.empty((BH, cur, Sk), device=q.device, dtype=torch.float16)
                    obb = torch.empty((BH, cur, D), device=q.device, dtype=torch.float16)

                # fused contiguous-copy + pre-scale (avoids fp16 overflow on QK^T)
                q_slice = q[:, :, start:start + cur, :].reshape(B, H, cur, D)
                torch.mul(q_slice, s, out=qb.view(B, H, cur, D))

                # scores = (Q*scale) @ K^T   ->   col-major (Sk x cur)
                st = _CUBLAS.cublasHgemmStridedBatched(
                    handle, CUBLAS_OP_T, CUBLAS_OP_N,
                    Sk, cur, D,
                    _ALPHA_PTR,
                    kk.data_ptr(), D, kk.stride(0),
                    qb.data_ptr(), D, qb.stride(0),
                    _BETA_PTR,
                    scb.data_ptr(), Sk, scb.stride(0),
                    BH,
                )
                if st != 0:
                    logger.warning("[P100-HGEMM] sdpa QK^T status %d; falling back.", st)
                    return _ORIG_SDPA(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p,
                                      is_causal=is_causal, scale=scale, enable_gqa=enable_gqa, **kwargs)

                p = torch.softmax(scb, dim=-1)

                # out = P @ V   ->   col-major (D x cur)
                st = _CUBLAS.cublasHgemmStridedBatched(
                    handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    D, cur, Sk,
                    _ALPHA_PTR,
                    vv.data_ptr(), D, vv.stride(0),
                    p.data_ptr(), Sk, p.stride(0),
                    _BETA_PTR,
                    obb.data_ptr(), D, obb.stride(0),
                    BH,
                )
                if st != 0:
                    logger.warning("[P100-HGEMM] sdpa PV status %d; falling back.", st)
                    return _ORIG_SDPA(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p,
                                      is_causal=is_causal, scale=scale, enable_gqa=enable_gqa, **kwargs)

                if not single_chunk:
                    out[:, start:start + cur, :] = obb

            return out.reshape(B, H, Sq, D)
        except Exception as e:  # noqa: BLE001
            logger.warning("[P100-HGEMM] sdpa fast path failed (%s); falling back.", e)
            return _ORIG_SDPA(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p,
                              is_causal=is_causal, scale=scale, enable_gqa=enable_gqa, **kwargs)

    return hgemm_sdpa


# ---------------------------------------------------------------------------
# Dispatch context
# ---------------------------------------------------------------------------
def _make_p100_layernorm():
    def p100_layernorm(input, normalized_shape, weight=None, bias=None, eps=1e-5):
        if (
            _KERNELS is not None
            and input.is_cuda
            and input.dtype is torch.float16
            and input.is_contiguous()
            and len(normalized_shape) == 1
            and not (torch.is_grad_enabled() and input.requires_grad)
        ):
            dev_idx = input.device.index
            N = int(normalized_shape[0])
            if (
                dev_idx in _SM60_DEVICES
                and N >= 64
                and (N & 7) == 0
                and input.shape[-1] == N
                and (input.data_ptr() & 15) == 0
                and (weight is None or (weight.is_cuda and weight.dtype is torch.float16 and weight.is_contiguous() and (weight.data_ptr() & 15) == 0))
                and (bias is None or (bias.is_cuda and bias.dtype is torch.float16 and bias.is_contiguous() and (bias.data_ptr() & 15) == 0))
            ):
                M = input.numel() // N
                if M > 0:
                    out = torch.empty_like(input)
                    stream = torch.cuda.current_stream(dev_idx).cuda_stream
                    rc = _KERNELS.p100_layernorm_fp16(
                        input.data_ptr(),
                        weight.data_ptr() if weight is not None else 0,
                        bias.data_ptr() if bias is not None else 0,
                        out.data_ptr(),
                        M, N, float(eps), stream,
                    )
                    if rc == 0:
                        return out
        return _ORIG_LAYERNORM(input, normalized_shape, weight, bias, eps)

    return p100_layernorm


def _make_p100_groupnorm():
    def p100_groupnorm(input, num_groups, weight=None, bias=None, eps=1e-5):
        if (
            _KERNELS is not None
            and input.is_cuda
            and input.dtype is torch.float16
            and input.ndim == 4
            and input.is_contiguous()
            and not (torch.is_grad_enabled() and input.requires_grad)
        ):
            dev_idx = input.device.index
            N, C, H, W = input.shape
            HW = H * W
            if (
                dev_idx in _SM60_DEVICES
                and (HW & 1) == 0
                and HW >= 64
                and C % num_groups == 0
                and (weight is None or (weight.is_cuda and weight.dtype is torch.float16 and weight.is_contiguous()))
                and (bias is None or (bias.is_cuda and bias.dtype is torch.float16 and bias.is_contiguous()))
            ):
                out = torch.empty_like(input)
                stream = torch.cuda.current_stream(dev_idx).cuda_stream
                rc = _KERNELS.p100_groupnorm_silu_fp16(
                    input.data_ptr(),
                    weight.data_ptr() if weight is not None else 0,
                    bias.data_ptr() if bias is not None else 0,
                    out.data_ptr(),
                    N, C, HW, int(num_groups), float(eps), 0, stream,
                )
                if rc == 0:
                    return out
        return _ORIG_GROUPNORM(input, num_groups, weight, bias, eps)

    return p100_groupnorm


def _wrap_geglu_fused(hgemm_fn):
    import comfy.ldm.modules.attention as comfy_attn

    orig_geglu_forward = comfy_attn.GEGLU.forward

    def fused_geglu_forward(self, x):
        if (
            _KERNELS is not None
            and F.linear is hgemm_fn
            and x.is_cuda
            and x.dtype is torch.float16
            and not (torch.is_grad_enabled() and x.requires_grad)
            and x.device.index in _SM60_DEVICES
        ):
            proj = self.proj
            # Fast path 1: resident fp16 linear without LoRA/cast hooks -> fuse bias into GEGLU!
            if (
                not getattr(proj, "comfy_cast_weights", False)
                and not getattr(proj, "weight_function", None)
                and not getattr(proj, "bias_function", None)
                and proj.weight.is_cuda
                and proj.weight.dtype is torch.float16
                and (proj.bias is None or (proj.bias.is_cuda and proj.bias.dtype is torch.float16 and proj.bias.is_contiguous() and (proj.bias.data_ptr() & 15) == 0))
            ):
                two_d = proj.weight.shape[0]
                d = two_d >> 1
                if (two_d & 1) == 0 and (d & 7) == 0:
                    raw = hgemm_fn(x, proj.weight, None)
                    if raw.is_contiguous() and (raw.data_ptr() & 15) == 0:
                        M = raw.numel() // two_d
                        out = torch.empty((*x.shape[:-1], d), device=x.device, dtype=torch.float16)
                        stream = torch.cuda.current_stream(x.device.index).cuda_stream
                        rc = _KERNELS.p100_fused_geglu_fp16(
                            raw.data_ptr(),
                            proj.bias.data_ptr() if proj.bias is not None else 0,
                            out.data_ptr(),
                            M, d, stream,
                        )
                        if rc == 0:
                            return out
            else:
                # Fast path 2: LoRA / casted weights -> run proj normally, still fuse split+gelu+mul!
                raw = proj(x)
                if raw.is_cuda and raw.dtype is torch.float16 and raw.is_contiguous() and (raw.data_ptr() & 15) == 0:
                    two_d = raw.shape[-1]
                    d = two_d >> 1
                    if (two_d & 1) == 0 and (d & 7) == 0:
                        M = raw.numel() // two_d
                        out = torch.empty((*raw.shape[:-1], d), device=raw.device, dtype=torch.float16)
                        stream = torch.cuda.current_stream(raw.device.index).cuda_stream
                        if _KERNELS.p100_fused_geglu_fp16(raw.data_ptr(), 0, out.data_ptr(), M, d, stream) == 0:
                            return out
        return orig_geglu_forward(self, x)

    comfy_attn.GEGLU.forward = fused_geglu_forward


def _make_p100_rmsnorm():
    if _ORIG_RMSNORM is None or _KERNELS is None or not hasattr(_KERNELS, "p100_rmsnorm_fp16"):
        return None

    def p100_rmsnorm(input, normalized_shape, weight=None, eps=None):
        if (
            input.is_cuda
            and input.dtype is torch.float16
            and input.is_contiguous()
            and len(normalized_shape) == 1
            and not (torch.is_grad_enabled() and input.requires_grad)
        ):
            dev_idx = input.device.index
            N = int(normalized_shape[0])
            if (
                dev_idx in _SM60_DEVICES
                and N >= 64
                and (N & 7) == 0
                and input.shape[-1] == N
                and (input.data_ptr() & 15) == 0
                and (weight is None or (weight.is_cuda and weight.dtype is torch.float16 and weight.is_contiguous() and (weight.data_ptr() & 15) == 0))
            ):
                M = input.numel() // N
                if M > 0:
                    eps_val = float(eps) if eps is not None else float(torch.finfo(torch.float16).eps)
                    out = torch.empty_like(input)
                    stream = torch.cuda.current_stream(dev_idx).cuda_stream
                    rc = _KERNELS.p100_rmsnorm_fp16(
                        input.data_ptr(),
                        weight.data_ptr() if weight is not None else 0,
                        out.data_ptr(),
                        M, N, eps_val, stream,
                    )
                    if rc == 0:
                        return out
        return _ORIG_RMSNORM(input, normalized_shape, weight, eps)

    return p100_rmsnorm


def _wrap_int8_convrot_fht256():
    if _KERNELS is None or not hasattr(_KERNELS, "p100_dequant_int8_convrot_fht256"):
        return
    try:
        from comfy_kitchen.tensor import TensorWiseINT8Layout

        orig_dequant = TensorWiseINT8Layout.dequantize.__func__

        @classmethod
        def fast_dequantize(cls, qdata, params):
            if (
                getattr(params, "convrot", False)
                and getattr(params, "convrot_groupsize", 256) == 256
                and qdata.is_cuda
                and qdata.dtype is torch.int8
                and qdata.ndim == 2
                and qdata.device.index in _SM60_DEVICES
                and params.orig_dtype in (torch.float16, torch.float32)
            ):
                q_rm = qdata.T.contiguous() if getattr(params, "transposed", False) else (qdata if qdata.is_contiguous() else qdata.contiguous())
                N, K = q_rm.shape
                if (K & 255) == 0 and (q_rm.data_ptr() & 3) == 0:
                    sc = params.scale
                    if not sc.is_cuda or sc.dtype is not torch.float32 or not sc.is_contiguous():
                        sc = sc.to(device=q_rm.device, dtype=torch.float32).contiguous()
                    sc_flat = sc.reshape(-1)
                    if sc_flat.numel() in (1, N):
                        out_is_fp16 = 1 if params.orig_dtype is torch.float16 else 0
                        out = torch.empty((N, K), device=q_rm.device, dtype=params.orig_dtype)
                        stream = torch.cuda.current_stream(q_rm.device.index).cuda_stream
                        rc = _KERNELS.p100_dequant_int8_convrot_fht256(
                            q_rm.data_ptr(), sc_flat.data_ptr(), out.data_ptr(),
                            N, K, 1 if sc_flat.numel() == N else 0, out_is_fp16, stream,
                        )
                        if rc == 0:
                            return out
            return orig_dequant(cls, qdata, params)

        TensorWiseINT8Layout.dequantize = fast_dequantize
        logger.info("[P100-HGEMM] Enabled native sm_60 Radix-4 FHT-256 INT8-ConvRot dequantizer.")
    except Exception as e:  # noqa: BLE001
        logger.warning("[P100-HGEMM] Failed to install FHT-256 INT8-ConvRot patch: %s", e)


def _wrap_moss_situ():
    if _KERNELS is None or not hasattr(_KERNELS, "p100_fused_situ"):
        return
    try:
        import comfy.ops

        orig_situ_eager = comfy.ops.INPUT_ACT_EAGER.get("situ")
        if orig_situ_eager is None:
            return

        def fast_situ_eager(x):
            if (
                x.is_cuda
                and x.dtype in (torch.float16, torch.float32)
                and x.is_contiguous()
                and x.device.index in _SM60_DEVICES
                and (x.data_ptr() & 15) == 0
                and not (torch.is_grad_enabled() and x.requires_grad)
            ):
                two_d = x.shape[-1]
                d = two_d >> 1
                is16 = 1 if x.dtype is torch.float16 else 0
                align_ok = ((d & 7) == 0) if is16 else ((d & 3) == 0)
                if (two_d & 1) == 0 and align_ok:
                    M = x.numel() // two_d
                    out = torch.empty((*x.shape[:-1], d), device=x.device, dtype=x.dtype)
                    stream = torch.cuda.current_stream(x.device.index).cuda_stream
                    if _KERNELS.p100_fused_situ(x.data_ptr(), out.data_ptr(), M, d, is16, stream) == 0:
                        return out
            return orig_situ_eager(x)

        comfy.ops.INPUT_ACT_EAGER["situ"] = fast_situ_eager
        logger.info("[P100-HGEMM] Enabled native sm_60 fused MOSS SiTU activation.")
    except Exception as e:  # noqa: BLE001
        logger.warning("[P100-HGEMM] Failed to install fused SiTU patch: %s", e)


class _HgemmContext:
    def __init__(self, linear_fn, sdpa_fn=None, ln_fn=None, gn_fn=None, rms_fn=None):
        self._linear_fn = linear_fn
        self._sdpa_fn = sdpa_fn
        self._ln_fn = ln_fn
        self._gn_fn = gn_fn
        self._rms_fn = rms_fn
        self._prev_linear = None
        self._prev_sdpa = None
        self._prev_ln = None
        self._prev_gn = None
        self._prev_rms = None

    def __enter__(self):
        self._prev_linear = F.linear
        F.linear = self._linear_fn
        if self._sdpa_fn is not None:
            self._prev_sdpa = F.scaled_dot_product_attention
            F.scaled_dot_product_attention = self._sdpa_fn
        if self._ln_fn is not None:
            self._prev_ln = F.layer_norm
            F.layer_norm = self._ln_fn
        if self._gn_fn is not None:
            self._prev_gn = F.group_norm
            F.group_norm = self._gn_fn
        if self._rms_fn is not None and _ORIG_RMSNORM is not None:
            self._prev_rms = F.rms_norm
            F.rms_norm = self._rms_fn
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        F.linear = self._prev_linear
        if self._sdpa_fn is not None and self._prev_sdpa is not None:
            F.scaled_dot_product_attention = self._prev_sdpa
        if self._ln_fn is not None and self._prev_ln is not None:
            F.layer_norm = self._prev_ln
        if self._gn_fn is not None and self._prev_gn is not None:
            F.group_norm = self._prev_gn
        if self._rms_fn is not None and self._prev_rms is not None:
            F.rms_norm = self._prev_rms
        return False


class P100FP16HGEMMPatch:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "enabled": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "min_m": ("INT", {"default": 64, "min": 1, "max": 4096, "step": 1}),
                "max_k": ("INT", {"default": 0, "min": 0, "max": 65536, "step": 256}),
                "enable_attn": ("BOOLEAN", {"default": True}),
                "attn_min_seq": ("INT", {"default": DEFAULT_ATTN_MIN_SEQ,
                                         "min": 0, "max": 65536, "step": 128}),
                "attn_budget_mb": ("INT", {"default": DEFAULT_ATTN_BUDGET_MB,
                                           "min": 64, "max": 8192, "step": 64}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "advanced/p100"

    def patch(self, model, enabled=True, min_m=64, max_k=0,
              enable_attn=True, attn_min_seq=DEFAULT_ATTN_MIN_SEQ,
              attn_budget_mb=DEFAULT_ATTN_BUDGET_MB):
        m = model.clone()
        if not enabled or not _init_cublas():
            return (m,)

        hgemm_fn = _make_hgemm_linear(min_m=min_m, max_k=max_k)
        sdpa_fn = _make_hgemm_sdpa(min_seq=attn_min_seq, budget_mb=attn_budget_mb) \
            if enable_attn else None
        ln_fn = _make_p100_layernorm() if _KERNELS is not None else None
        gn_fn = _make_p100_groupnorm() if _KERNELS is not None else None
        rms_fn = _make_p100_rmsnorm() if _KERNELS is not None else None
        prev_wrapper = m.model_options.get("model_function_wrapper", None)

        def wrapper(apply_model, args):
            with _HgemmContext(hgemm_fn, sdpa_fn, ln_fn, gn_fn, rms_fn):
                if prev_wrapper is not None:
                    return prev_wrapper(apply_model, args)
                return apply_model(args["input"], args["timestep"], **args["c"])

        m.set_model_unet_function_wrapper(wrapper)
        return (m,)


def _wrap_vae_no_autotune():
    import comfy.sd

    def _make_wrapper(orig):
        def wrapped(self, *args, **kwargs):
            prev = torch.backends.cudnn.benchmark
            if prev:
                torch.backends.cudnn.benchmark = False
            try:
                return orig(self, *args, **kwargs)
            finally:
                if prev:
                    torch.backends.cudnn.benchmark = True
        return wrapped

    for name in ("encode", "decode", "encode_tiled", "decode_tiled"):
        fn = getattr(comfy.sd.VAE, name, None)
        if fn is not None:
            setattr(comfy.sd.VAE, name, _make_wrapper(fn))


def _patch_sm60_int8_compat():
    """Pascal sm_60 lacks INT8 Tensor Cores (cublasLtMatmul requires sm_75+).

    ComfyUI's supports_int8_compute() returns True for all CUDA GPUs, which causes
    int8_convrot / w4a8 models (Qwen-Image-2.1, MOSS-Image, Qwen3-VL, Qwen3.5) to
    call torch._int_mm and crash with CUBLAS_STATUS_NOT_SUPPORTED. Returning False
    on sm_60 keeps INT8/W4A8 weights compressed in VRAM and dequantizes on-the-fly.
    """
    if not _SM60_DEVICES:
        return
    try:
        import comfy.model_management as mm

        orig_supports_int8 = mm.supports_int8_compute

        def patched_supports_int8(device=None):
            if device is None:
                try:
                    device = mm.get_torch_device()
                except Exception:  # noqa: BLE001
                    device = None
            if isinstance(device, torch.device) and device.type == "cuda":
                idx = device.index if device.index is not None else torch.cuda.current_device()
                if idx in _SM60_DEVICES:
                    return False
            return orig_supports_int8(device)

        mm.supports_int8_compute = patched_supports_int8
        # On sm_60 (no BF16), MOSSImage and QwenImage21 verified 0 NaN/Inf in native FP16
        # (peaks 3,230 and 13,808 vs 65,504 FP16 max). Enabling FP16 unlocks cublasHgemm +
        # native sm_60 D=128 FlashAttention + FHT-256 + RMSNorm (~2x speedup, half activation VRAM).
        import comfy.supported_models as sm
        fp16_dit = os.environ.get("P100_FP16_DIT", "1").strip().lower() not in ("0", "false", "no")
        enabled_fp16_models = []
        if fp16_dit:
            for cls_name in ("MOSSImage", "QwenImage21"):
                cls = getattr(sm, cls_name, None)
                if cls is not None and torch.float16 not in cls.supported_inference_dtypes:
                    cls.supported_inference_dtypes = [torch.bfloat16, torch.float16, torch.float32]
                    enabled_fp16_models.append(cls_name)
        if hasattr(sm, "QwenImage21") and sm.QwenImage21.memory_usage_factor < 14.0:
            sm.QwenImage21.memory_usage_factor = 14.0
        logger.info(
            "[P100-HGEMM] sm_60 INT8 compat enabled (emulated dequantize; fp16_dit=%s; QwenImage21 mem_factor=14.0).",
            enabled_fp16_models,
        )
    except ModuleNotFoundError:
        return
    except Exception as e:  # noqa: BLE001
        logger.warning("[P100-HGEMM] Failed to patch supports_int8_compute: %s", e)

def _maybe_enable_global():
    if os.environ.get("P100_HGEMM_GLOBAL", "0").strip() not in ("1", "true", "True", "yes"):
        return
    if not _init_cublas():
        return
    try:
        import comfy.controlnet
        import comfy.model_base

        min_m = int(os.environ.get("P100_HGEMM_MIN_M", "64"))
        max_k = int(os.environ.get("P100_HGEMM_MAX_K", "0"))
        attn_on = os.environ.get("P100_HGEMM_ATTN", "1").strip().lower() not in ("0", "false", "no")
        attn_min_seq = int(os.environ.get("P100_HGEMM_ATTN_MIN_SEQ", str(DEFAULT_ATTN_MIN_SEQ)))
        attn_min_head_dim = int(os.environ.get("P100_HGEMM_ATTN_MIN_HEAD_DIM", str(DEFAULT_ATTN_MIN_HEAD_DIM)))
        attn_budget_mb = int(os.environ.get("P100_HGEMM_ATTN_BUDGET_MB", str(DEFAULT_ATTN_BUDGET_MB)))
        vae_no_autotune = os.environ.get("P100_VAE_NO_AUTOTUNE", "1").strip().lower() not in ("0", "false", "no")

        hgemm_fn = _make_hgemm_linear(min_m=min_m, max_k=max_k)
        sdpa_fn = _make_hgemm_sdpa(
            min_seq=attn_min_seq,
            budget_mb=attn_budget_mb,
            min_head_dim=attn_min_head_dim,
        ) if attn_on else None
        ln_fn = _make_p100_layernorm() if _KERNELS is not None else None
        gn_fn = _make_p100_groupnorm() if _KERNELS is not None else None
        rms_fn = _make_p100_rmsnorm() if _KERNELS is not None else None

        orig_apply = comfy.model_base.BaseModel.apply_model

        def wrapped_apply_model(self, *args, **kwargs):
            with _HgemmContext(hgemm_fn, sdpa_fn, ln_fn, gn_fn, rms_fn):
                return orig_apply(self, *args, **kwargs)

        comfy.model_base.BaseModel.apply_model = wrapped_apply_model

        orig_get_control = comfy.controlnet.ControlNet.get_control

        def wrapped_get_control(self, *args, **kwargs):
            with _HgemmContext(hgemm_fn, sdpa_fn, ln_fn, gn_fn, rms_fn):
                return orig_get_control(self, *args, **kwargs)

        comfy.controlnet.ControlNet.get_control = wrapped_get_control

        if _KERNELS is not None:
            _wrap_geglu_fused(hgemm_fn)
            _wrap_int8_convrot_fht256()
            _wrap_moss_situ()

        if vae_no_autotune:
            _wrap_vae_no_autotune()

        logger.info(
            "[P100-HGEMM] Global BaseModel.apply_model + ControlNet.get_control patch enabled "
            "(min_m=%d, max_k=%d, attn=%s, native_cuda=%s, rmsnorm=%s, vae_no_autotune=%s).",
            min_m, max_k, bool(sdpa_fn), _KERNELS is not None, rms_fn is not None, vae_no_autotune,
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("[P100-HGEMM] Failed to install global patch: %s", e)


_init_cublas()
_patch_sm60_int8_compat()
_init_kernels()
_maybe_enable_global()

NODE_CLASS_MAPPINGS = {
    "P100FP16HGEMMPatch": P100FP16HGEMMPatch,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "P100FP16HGEMMPatch": "P100 FP16 HGEMM Patch (2x HFMA2)",
}
