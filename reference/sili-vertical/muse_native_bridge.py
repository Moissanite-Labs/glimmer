# SPDX-License-Identifier: Apache-2.0
"""Fail-closed ctypes bridge to libsili_vertical.so (C11 AVX2 + CUDA sm_86).

Pure stdlib (zero top-level numpy/torch imports, zero bare asserts).
"""
from __future__ import annotations

from array import array
import ctypes
from pathlib import Path
from typing import Any, Sequence

from .codecs_ref import (
    CODEC_D4_SHIFT256_H64,
    CODEC_E8_H64,
    CODEC_E8_PLE_OFFLINE,
    SiliVerticalError,
    require,
    require_exact_int,
)

SV_OK = 0
SV_ERR_CUDA_UNAVAILABLE = -14
SV_ERR_NAN_SCALE = -17
SV_ERR_NAN_INPUT = -18
SV_ERR_UNSTABLE_DECAY = -19
SV_CPU_FEAT_AVX2 = 1 << 0
SV_CPU_FEAT_FMA = 1 << 1
SV_CPU_FEAT_AVX512 = 1 << 2


class SvSlqwHeader(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("header_bytes", ctypes.c_uint32),
        ("sku_id", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("num_layers", ctypes.c_uint32),
        ("hidden_size", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("num_experts", ctypes.c_uint32),
        ("top_k", ctypes.c_uint32),
        ("moe_intermediate_size", ctypes.c_uint32),
        ("hc_count", ctypes.c_uint32),
        ("hc_lowrank", ctypes.c_uint32),
        ("ple_layer_idx", ctypes.c_uint32),
        ("ple_num_heads", ctypes.c_uint32),
        ("ple_head_dim", ctypes.c_uint32),
        ("bos_token_id", ctypes.c_uint32),
        ("eos_token_id", ctypes.c_uint32),
        ("routed_vram_experts", ctypes.c_uint32),
        ("routed_cpu_experts", ctypes.c_uint32),
        ("num_tensors", ctypes.c_uint32),
        ("manifest_offset", ctypes.c_uint64),
        ("manifest_bytes", ctypes.c_uint64),
        ("payload_offset", ctypes.c_uint64),
        ("payload_bytes", ctypes.c_uint64),
        ("payload_crc32", ctypes.c_uint32),
        ("iris_step_fmix32", ctypes.c_uint32),
        ("iris_full_fmix32", ctypes.c_uint32),
        ("manifest_crc32", ctypes.c_uint32),
        ("payload_sha256", ctypes.c_uint8 * 32),
        ("family_id", ctypes.c_uint32),
        ("attn_mask", ctypes.c_uint32),
        ("ssm_kind", ctypes.c_uint32),
        ("ffn_act", ctypes.c_uint32),
        ("n_global_attn_layers", ctypes.c_uint32),
        ("n_ssm_layers", ctypes.c_uint32),
        ("swa_window", ctypes.c_uint32),
        ("global_head_dim", ctypes.c_uint32),
    ]


class SvSlqwMmap(ctypes.Structure):
    _fields_ = [
        ("fd", ctypes.c_int),
        ("base", ctypes.c_void_p),
        ("file_size", ctypes.c_uint64),
        ("hdr", SvSlqwHeader),
    ]


class SvEndocrineParams(ctypes.Structure):
    _fields_ = [
        ("decay_alpha", ctypes.c_uint32),
        ("h_max", ctypes.c_uint32),
        ("b_min", ctypes.c_uint32),
        ("alarm_theta", ctypes.c_uint32),
        ("rho_step", ctypes.c_uint32),
        ("rho_max", ctypes.c_uint32),
        ("c_base", ctypes.c_uint32),
        ("c_safe", ctypes.c_uint32),
    ]


class SvEndocrineState(ctypes.Structure):
    _fields_ = [
        ("h_tonic", ctypes.c_uint32),
        ("h_phasic", ctypes.c_uint32),
        ("lora_norm", ctypes.c_uint32),
    ]


class SvTelemetryInput(ctypes.Structure):
    _fields_ = [
        ("surprise", ctypes.c_uint32),
        ("headroom", ctypes.c_uint32),
        ("alarm", ctypes.c_uint32),
        ("req_pathway", ctypes.c_uint32),
        ("center1_reward", ctypes.c_uint32),
    ]


class SvEndocrineStepOut(ctypes.Structure):
    _fields_ = [
        ("next_state", SvEndocrineState),
        ("g_somatic", ctypes.c_uint32),
        ("g_safe", ctypes.c_uint32),
        ("g_plast", ctypes.c_uint32),
        ("g_risky", ctypes.c_uint32),
        ("lora_delta", ctypes.c_uint32),
    ]


def _default_lib_path() -> Path:
    return Path(__file__).resolve().parents[2] / "build" / "libsili_vertical.so"


def _to_f32_array(vals: Sequence[float] | array) -> array:
    if isinstance(vals, array) and vals.typecode == "f":
        return vals
    return array("f", vals)


def _buf_ptr_u8(buf: bytes | bytearray | memoryview) -> tuple[ctypes.c_void_p, Any]:
    if isinstance(buf, bytes):
        c_buf = ctypes.c_char_p(buf)
        return ctypes.cast(c_buf, ctypes.c_void_p), c_buf
    if isinstance(buf, bytearray):
        arr = (ctypes.c_uint8 * len(buf)).from_buffer(buf)
        return ctypes.cast(arr, ctypes.c_void_p), arr
    if isinstance(buf, memoryview):
        b = buf.tobytes()
        c_buf = ctypes.c_char_p(b)
        return ctypes.cast(c_buf, ctypes.c_void_p), c_buf
    raise SiliVerticalError("BAD_U8_BUF", f"unsupported buffer type {type(buf).__name__}")


def _buf_ptr_f32(arr: array) -> ctypes.POINTER(ctypes.c_float):
    addr, _ = arr.buffer_info()
    return ctypes.cast(addr, ctypes.POINTER(ctypes.c_float))


class SlqwMmapHandle:
    """Context-managed fail-closed wrapper around C11 sv_slqw_mmap_t."""

    def __init__(self, bridge: "NativeEngine", path: Path) -> None:
        self._bridge = bridge
        self._lib = bridge._lib
        self._mm = SvSlqwMmap()
        self._open = False
        rc = self._lib.sv_slqw_open(str(path).encode("utf-8"), ctypes.byref(self._mm))
        require(rc == SV_OK, f"SLQW_OPEN_ERR_{rc}", f"sv_slqw_open failed with rc={rc} for {path.name}")
        self._open = True

    @property
    def file_size(self) -> int:
        require(self._open, "SLQW_CLOSED", "mmap handle is closed")
        return int(self._mm.file_size)

    @property
    def payload_offset(self) -> int:
        require(self._open, "SLQW_CLOSED", "mmap handle is closed")
        return int(self._mm.hdr.payload_offset)

    @property
    def payload_bytes(self) -> int:
        require(self._open, "SLQW_CLOSED", "mmap handle is closed")
        return int(self._mm.hdr.payload_bytes)

    @property
    def header(self) -> SvSlqwHeader:
        require(self._open, "SLQW_CLOSED", "mmap handle is closed")
        return self._mm.hdr

    def read_manifest_bytes(self) -> bytes:
        require(self._open, "SLQW_CLOSED", "mmap handle is closed")
        off = int(self._mm.hdr.manifest_offset)
        nbytes = int(self._mm.hdr.manifest_bytes)
        ptr = self.slice_ptr(off, nbytes)
        return ctypes.string_at(ptr, nbytes)

    def read_bytes(self, offset: int, length: int) -> bytes:
        require(self._open, "SLQW_CLOSED", "mmap handle is closed")
        if length == 0:
            return b""
        ptr = self.slice_ptr(offset, length)
        return ctypes.string_at(ptr, length)

    def copy_to_cuda_devptr(
        self, offset: int, length: int, dst_devptr: int, *, drop_page_cache: bool = False
    ) -> None:
        require(self._open, "SLQW_CLOSED", "mmap handle is closed")
        rc = self._lib.sv_cuda_memcpy_h2d_from_mmap(
            ctypes.byref(self._mm),
            ctypes.c_uint64(offset),
            ctypes.c_uint64(length),
            ctypes.c_uint64(dst_devptr),
            1 if drop_page_cache else 0,
        )
        require(rc == SV_OK, f"SLQW_H2D_ERR_{rc}", f"sv_cuda_memcpy_h2d_from_mmap failed rc={rc}")

    def verify_payload_crc32(self) -> None:
        require(self._open, "SLQW_CLOSED", "mmap handle is closed")
        rc = self._lib.sv_slqw_verify_payload_crc32(ctypes.byref(self._mm))
        require(rc == SV_OK, f"SLQW_CRC_ERR_{rc}", f"payload CRC32 verification failed rc={rc}")

    def prefetch_range(self, offset: int, length: int) -> None:
        require(self._open, "SLQW_CLOSED", "mmap handle is closed")
        rc = self._lib.sv_slqw_prefetch_range(ctypes.byref(self._mm), ctypes.c_uint64(offset), ctypes.c_uint64(length))
        require(rc == SV_OK, f"SLQW_PREFETCH_ERR_{rc}", f"madvise(MADV_WILLNEED) failed rc={rc}")

    def drop_page_cache(self, offset: int = 0, length: int = 0) -> None:
        require(self._open, "SLQW_CLOSED", "mmap handle is closed")
        rc = self._lib.sv_slqw_drop_page_cache(ctypes.byref(self._mm), ctypes.c_uint64(offset), ctypes.c_uint64(length))
        require(rc == SV_OK, f"SLQW_DROP_ERR_{rc}", f"posix_fadvise(DONTNEED) failed rc={rc}")

    def slice_ptr(self, offset: int, length: int) -> ctypes.c_void_p:
        require(self._open, "SLQW_CLOSED", "mmap handle is closed")
        ptr = self._lib.sv_slqw_slice_ptr(ctypes.byref(self._mm), ctypes.c_uint64(offset), ctypes.c_uint64(length))
        require(ptr is not None and int(ptr) != 0, "SLQW_SLICE_OOB", f"slice OOB offset={offset} length={length}")
        return ctypes.c_void_p(ptr)

    def touch_pages_sum(self, offset: int = 0, length: int = 0) -> int:
        require(self._open, "SLQW_CLOSED", "mmap handle is closed")
        csum = ctypes.c_uint64(0)
        rc = self._lib.sv_slqw_touch_pages_sum(
            ctypes.byref(self._mm), ctypes.c_uint64(offset), ctypes.c_uint64(length), ctypes.byref(csum)
        )
        require(rc == SV_OK, f"SLQW_TOUCH_ERR_{rc}", f"touch_pages_sum failed rc={rc}")
        return int(csum.value)

    def close(self) -> None:
        if self._open:
            self._lib.sv_slqw_close(ctypes.byref(self._mm))
            self._open = False

    def __enter__(self) -> "SlqwMmapHandle":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class NativeEngine:
    """Loaded libsili_vertical.so engine exposing C11 AVX2 + CUDA sm_86 vertical primitives."""

    def __init__(self, lib_path: Path | None = None) -> None:
        p = _default_lib_path() if lib_path is None else Path(lib_path)
        require(p.is_file(), "LIB_NOT_FOUND", f"shared library not built: {p.name} (run `make lib`)")
        self._lib = ctypes.CDLL(str(p))
        self._bind_signatures()

    def _bind_signatures(self) -> None:
        L = self._lib
        c_u8p = ctypes.c_void_p
        c_f32p = ctypes.POINTER(ctypes.c_float)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_i64p = ctypes.POINTER(ctypes.c_int64)
        c_f64p = ctypes.POINTER(ctypes.c_double)
        c_u64p = ctypes.POINTER(ctypes.c_uint64)

        L.sv_cpu_features.argtypes = []
        L.sv_cpu_features.restype = ctypes.c_int
        L.sv_cuda_available.argtypes = []
        L.sv_cuda_available.restype = ctypes.c_int

        L.sv_slqw_open.argtypes = [ctypes.c_char_p, ctypes.POINTER(SvSlqwMmap)]
        L.sv_slqw_open.restype = ctypes.c_int
        L.sv_slqw_close.argtypes = [ctypes.POINTER(SvSlqwMmap)]
        L.sv_slqw_close.restype = None
        L.sv_slqw_verify_payload_crc32.argtypes = [ctypes.POINTER(SvSlqwMmap)]
        L.sv_slqw_verify_payload_crc32.restype = ctypes.c_int
        L.sv_slqw_prefetch_range.argtypes = [ctypes.POINTER(SvSlqwMmap), ctypes.c_uint64, ctypes.c_uint64]
        L.sv_slqw_prefetch_range.restype = ctypes.c_int
        L.sv_slqw_drop_page_cache.argtypes = [ctypes.POINTER(SvSlqwMmap), ctypes.c_uint64, ctypes.c_uint64]
        L.sv_slqw_drop_page_cache.restype = ctypes.c_int
        L.sv_slqw_slice_ptr.argtypes = [ctypes.POINTER(SvSlqwMmap), ctypes.c_uint64, ctypes.c_uint64]
        L.sv_slqw_slice_ptr.restype = ctypes.c_void_p
        L.sv_slqw_touch_pages_sum.argtypes = [
            ctypes.POINTER(SvSlqwMmap), ctypes.c_uint64, ctypes.c_uint64, c_u64p
        ]
        L.sv_slqw_touch_pages_sum.restype = ctypes.c_int

        L.sv_gemv_d4_shift256_h64_cpu.argtypes = [c_u8p, c_f32p, c_f32p, ctypes.c_size_t, ctypes.c_size_t]
        L.sv_gemv_d4_shift256_h64_cpu.restype = ctypes.c_int
        L.sv_gemv_e8_h64_cpu.argtypes = [c_u8p, c_f32p, c_f32p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int]
        L.sv_gemv_e8_h64_cpu.restype = ctypes.c_int
        L.sv_gemv_e8_ple_gl128_cpu.argtypes = [c_u8p, c_f32p, c_f32p, c_f32p, ctypes.c_size_t, ctypes.c_size_t]
        L.sv_gemv_e8_ple_gl128_cpu.restype = ctypes.c_int
        L.sv_tiled_lm_head_cpu.argtypes = [
            c_u8p, ctypes.c_uint32, c_f32p, c_f32p,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, c_i32p, c_f32p,
        ]
        L.sv_tiled_lm_head_cpu.restype = ctypes.c_int

        L.sv_nvfp4_pack_cpu.argtypes = [c_f32p, c_u8p, c_u8p, ctypes.c_size_t, ctypes.c_size_t]
        L.sv_nvfp4_pack_cpu.restype = ctypes.c_int
        L.sv_nvfp4_unpack_cpu.argtypes = [c_u8p, c_u8p, c_f32p, ctypes.c_size_t, ctypes.c_size_t]
        L.sv_nvfp4_unpack_cpu.restype = ctypes.c_int
        L.sv_d4_shift256_pack_cpu.argtypes = [c_f32p, c_u8p, ctypes.c_size_t]
        L.sv_d4_shift256_pack_cpu.restype = ctypes.c_int
        L.sv_packed_q5_sparse_attn_cpu.argtypes = [
            c_f32p, c_f32p, c_u8p, c_u8p, c_u8p, c_u8p, c_u8p, c_f32p, c_i32p,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        ]
        L.sv_packed_q5_sparse_attn_cpu.restype = ctypes.c_int

        L.sv_causal_endocrine_step_c11.argtypes = [
            ctypes.POINTER(SvEndocrineParams),
            ctypes.POINTER(SvEndocrineState),
            ctypes.POINTER(SvTelemetryInput),
            ctypes.POINTER(SvEndocrineStepOut),
        ]
        L.sv_causal_endocrine_step_c11.restype = None
        L.sv_detreduce_sum_i64_c11.argtypes = [c_i64p, ctypes.c_size_t]
        L.sv_detreduce_sum_i64_c11.restype = ctypes.c_int64

        L.sv_gemv_d4_shift256_h64_cuda.argtypes = [
            c_u8p, c_f32p, c_f32p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, c_f64p
        ]
        L.sv_gemv_d4_shift256_h64_cuda.restype = ctypes.c_int
        L.sv_gemv_e8_h64_cuda.argtypes = [
            c_u8p, c_f32p, c_f32p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, c_f64p
        ]
        L.sv_gemv_e8_h64_cuda.restype = ctypes.c_int
        L.sv_gemv_e8_ple_gl128_cuda.argtypes = [
            c_u8p, c_f32p, c_f32p, c_f32p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, c_f64p
        ]
        L.sv_gemv_e8_ple_gl128_cuda.restype = ctypes.c_int
        L.sv_tiled_lm_head_cuda.argtypes = [
            c_u8p, ctypes.c_uint32, c_f32p, c_f32p,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            c_i32p, c_f32p, ctypes.c_int, c_f64p,
        ]
        L.sv_tiled_lm_head_cuda.restype = ctypes.c_int
        L.sv_packed_q5_sparse_attn_cuda.argtypes = [
            c_f32p, c_f32p, c_u8p, c_u8p, c_u8p, c_u8p, c_u8p, c_f32p, c_i32p,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_int, c_f64p,
        ]
        L.sv_packed_q5_sparse_attn_cuda.restype = ctypes.c_int
        L.sv_cuda_soak_burst.argtypes = [ctypes.c_size_t, ctypes.c_int, c_f64p]
        L.sv_cuda_soak_burst.restype = ctypes.c_int
        L.sv_cuda_mem_info.argtypes = [c_u64p, c_u64p]
        L.sv_cuda_mem_info.restype = ctypes.c_int
        L.sv_cuda_reset.argtypes = []
        L.sv_cuda_reset.restype = ctypes.c_int

        # End-to-end transformer C11 CPU kernels
        c_mmp = ctypes.POINTER(SvSlqwMmap)
        c_u64 = ctypes.c_uint64
        c_sz = ctypes.c_size_t
        L.sv_validate_mxfp8_scales_cpu.argtypes = [c_u8p, c_sz]
        L.sv_validate_mxfp8_scales_cpu.restype = ctypes.c_int
        L.sv_validate_fp8_scales_cpu.argtypes = [c_u8p, c_sz, c_sz]
        L.sv_validate_fp8_scales_cpu.restype = ctypes.c_int
        L.sv_gemv_mxfp8_g32_cpu.argtypes = [c_u8p, c_f32p, c_f32p, c_sz, c_sz]
        L.sv_gemv_mxfp8_g32_cpu.restype = ctypes.c_int
        L.sv_gemm_mxfp8_g32_cpu.argtypes = [c_u8p, c_f32p, c_f32p, c_sz, c_sz, c_sz]
        L.sv_gemm_mxfp8_g32_cpu.restype = ctypes.c_int
        L.sv_gemm_e8_h64_cpu.argtypes = [c_u8p, c_f32p, c_f32p, c_sz, c_sz, c_sz, ctypes.c_int]
        L.sv_gemm_e8_h64_cpu.restype = ctypes.c_int
        L.sv_gemm_d4_shift256_h64_cpu.argtypes = [c_u8p, c_f32p, c_f32p, c_sz, c_sz, c_sz]
        L.sv_gemm_d4_shift256_h64_cpu.restype = ctypes.c_int
        L.sv_dequant_mxfp8_g32_rows_cpu.argtypes = [c_u8p, c_f32p, c_sz, c_sz]
        L.sv_dequant_mxfp8_g32_rows_cpu.restype = ctypes.c_int
        L.sv_dequant_d4_shift256_h64_rows_cpu.argtypes = [c_u8p, c_f32p, c_sz, c_sz]
        L.sv_dequant_d4_shift256_h64_rows_cpu.restype = ctypes.c_int
        L.sv_gather_embed_mxfp8_cpu.argtypes = [c_mmp, c_u64, c_sz, c_sz, c_i64p, c_sz, c_f32p]
        L.sv_gather_embed_mxfp8_cpu.restype = ctypes.c_int
        L.sv_gather_ple_d4_cpu.argtypes = [c_mmp, c_u64p, c_sz, c_sz, c_sz, c_sz, c_i64p, c_sz, c_f32p]
        L.sv_gather_ple_d4_cpu.restype = ctypes.c_int
        L.sv_rms_norm_cpu.argtypes = [c_f32p, c_f32p, c_f32p, c_sz, c_sz, c_sz, ctypes.c_float, ctypes.c_int]
        L.sv_rms_norm_cpu.restype = ctypes.c_int
        L.sv_silu_mul_cpu.argtypes = [c_f32p, c_f32p, c_f32p, c_sz]
        L.sv_silu_mul_cpu.restype = ctypes.c_int
        L.sv_silu_mul_chunked_cpu.argtypes = [c_f32p, c_f32p, c_sz, c_sz]
        L.sv_silu_mul_chunked_cpu.restype = ctypes.c_int
        L.sv_rope_apply_bh_cpu.argtypes = [c_f32p, c_f32p, c_f32p, c_sz, c_sz, c_sz, c_sz, c_sz]
        L.sv_rope_apply_bh_cpu.restype = ctypes.c_int
        L.sv_moe_cold_experts_d4_cpu.argtypes = [
            c_mmp, c_u64, c_u64, c_u64, c_u64, c_sz, c_i32p, c_f32p, c_sz, c_f32p, c_f32p, c_sz, c_sz
        ]
        L.sv_moe_cold_experts_d4_cpu.restype = ctypes.c_int
        L.sv_moe_single_expert_batch_d4_cpu.argtypes = [
            c_mmp, c_u64, c_u64, c_u64, c_u64, c_f32p, c_f32p, c_f32p, c_sz, c_sz, c_sz
        ]
        L.sv_moe_single_expert_batch_d4_cpu.restype = ctypes.c_int

        # End-to-end transformer zero-copy device-pointer CUDA sm_86 kernels
        L.sv_cuda_memcpy_h2d_from_mmap.argtypes = [c_mmp, c_u64, c_u64, c_u64, ctypes.c_int]
        L.sv_cuda_memcpy_h2d_from_mmap.restype = ctypes.c_int
        L.sv_cuda_fwht64_devptr.argtypes = [c_u64, c_u64, c_sz, c_u64]
        L.sv_cuda_fwht64_devptr.restype = ctypes.c_int
        L.sv_cuda_gemm_e8_on_xrot_devptr.argtypes = [c_u64, c_u64, c_u64, c_sz, c_sz, c_sz, c_u64]
        L.sv_cuda_gemm_e8_on_xrot_devptr.restype = ctypes.c_int
        L.sv_cuda_linear_e8_h64_devptr.argtypes = [c_u64, c_u64, c_u64, c_u64, c_sz, c_sz, c_sz, ctypes.c_int, c_u64]
        L.sv_cuda_linear_e8_h64_devptr.restype = ctypes.c_int
        L.sv_cuda_linear_d4_shift256_h64_devptr.argtypes = [c_u64, c_u64, c_u64, c_u64, c_sz, c_sz, c_sz, c_u64]
        L.sv_cuda_linear_d4_shift256_h64_devptr.restype = ctypes.c_int
        L.sv_cuda_linear_mxfp8_g32_devptr.argtypes = [c_u64, c_u64, c_u64, c_sz, c_sz, c_sz, c_u64]
        L.sv_cuda_linear_mxfp8_g32_devptr.restype = ctypes.c_int
        L.sv_cuda_tiled_lm_head_devptr.argtypes = [
            c_u64, ctypes.c_uint32, c_u64, c_u64, c_u64, c_sz, c_sz, c_sz, c_u64
        ]
        L.sv_cuda_tiled_lm_head_devptr.restype = ctypes.c_int
        L.sv_cuda_rms_norm_devptr.argtypes = [
            c_u64, c_u64, c_u64, c_sz, c_sz, c_sz, ctypes.c_float, ctypes.c_int, c_u64
        ]
        L.sv_cuda_rms_norm_devptr.restype = ctypes.c_int
        L.sv_cuda_silu_mul_devptr.argtypes = [c_u64, c_u64, c_u64, c_sz, c_u64]
        L.sv_cuda_silu_mul_devptr.restype = ctypes.c_int
        L.sv_cuda_silu_mul_chunked_devptr.argtypes = [c_u64, c_u64, c_sz, c_sz, c_u64]
        L.sv_cuda_silu_mul_chunked_devptr.restype = ctypes.c_int
        L.sv_cuda_rope_apply_bh_devptr.argtypes = [c_u64, c_u64, c_u64, c_sz, c_sz, c_sz, c_sz, c_sz, c_u64]
        L.sv_cuda_rope_apply_bh_devptr.restype = ctypes.c_int
        L.sv_cuda_gdn_recurrent_step_devptr.argtypes = [
            c_u64, c_u64, c_u64, c_u64, c_u64, c_u64, c_u64, c_sz, c_sz, c_sz, c_sz, c_sz, c_u64
        ]
        L.sv_cuda_gdn_recurrent_step_devptr.restype = ctypes.c_int
        L.sv_cuda_moe_hot_dispatch_d4_devptr.argtypes = [
            c_u64, c_u64, c_u64, c_u64, c_i32p, c_f32p, c_sz, c_sz,
            c_u64, c_u64, c_u64, c_u64, c_u64, c_sz, c_sz, c_u64,
        ]
        L.sv_cuda_moe_hot_dispatch_d4_devptr.restype = ctypes.c_int
        L.sv_cuda_nvfp4_pack_devptr.argtypes = [c_u64, c_u64, c_u64, c_sz, c_sz, c_u64]
        L.sv_cuda_nvfp4_pack_devptr.restype = ctypes.c_int
        L.sv_cuda_nvfp4_gqa_decode_devptr.argtypes = [
            c_u64, c_u64, c_u64, c_u64, c_u64, c_u64, c_u64,
            c_sz, c_sz, c_sz, c_sz, c_sz, c_sz, c_u64,
        ]
        L.sv_cuda_nvfp4_gqa_decode_devptr.restype = ctypes.c_int

        # .slqw v5 Universal Adapters A1..A4 (C11 CPU + CUDA sm_86)
        L.sv_geglu_mul_cpu.argtypes = [c_f32p, c_f32p, c_f32p, c_sz]
        L.sv_geglu_mul_cpu.restype = ctypes.c_int
        L.sv_relu2_cpu.argtypes = [c_f32p, c_f32p, c_sz]
        L.sv_relu2_cpu.restype = ctypes.c_int
        L.sv_clamped_swiglu_cpu.argtypes = [
            c_f32p, c_f32p, c_f32p, c_f32p, c_f32p, c_sz, c_sz, ctypes.c_float, ctypes.c_float
        ]
        L.sv_clamped_swiglu_cpu.restype = ctypes.c_int
        L.sv_logit_softcap_cpu.argtypes = [c_f32p, c_f32p, c_sz, ctypes.c_float]
        L.sv_logit_softcap_cpu.restype = ctypes.c_int
        L.sv_cuda_geglu_mul_devptr.argtypes = [c_u64, c_u64, c_u64, c_sz, c_u64]
        L.sv_cuda_geglu_mul_devptr.restype = ctypes.c_int
        L.sv_cuda_relu2_devptr.argtypes = [c_u64, c_u64, c_sz, c_u64]
        L.sv_cuda_relu2_devptr.restype = ctypes.c_int
        L.sv_cuda_clamped_swiglu_devptr.argtypes = [
            c_u64, c_u64, c_u64, c_u64, c_u64, c_sz, c_sz, ctypes.c_float, ctypes.c_float, c_u64
        ]
        L.sv_cuda_clamped_swiglu_devptr.restype = ctypes.c_int
        L.sv_cuda_logit_softcap_devptr.argtypes = [c_u64, c_u64, c_sz, ctypes.c_float, c_u64]
        L.sv_cuda_logit_softcap_devptr.restype = ctypes.c_int

        L.sv_mamba2_recurrent_step_cpu.argtypes = [
            c_f32p, c_f32p, c_f32p, c_f32p, c_f32p, c_f32p, c_f32p, c_f32p,
            c_sz, c_sz, c_sz, c_sz, c_sz,
        ]
        L.sv_mamba2_recurrent_step_cpu.restype = ctypes.c_int
        L.sv_cuda_mamba2_recurrent_step_devptr.argtypes = [
            c_u64, c_u64, c_u64, c_u64, c_u64, c_u64, c_u64, c_u64,
            c_sz, c_sz, c_sz, c_sz, c_sz, c_u64,
        ]
        L.sv_cuda_mamba2_recurrent_step_devptr.restype = ctypes.c_int

        L.sv_nvfp4_gqa_v5_decode_cpu.argtypes = [
            c_f32p, c_u8p, c_u8p, c_u8p, c_u8p, c_f32p, c_f32p, c_f32p, c_f32p,
            c_sz, c_sz, c_sz, c_sz, c_sz, c_sz, ctypes.c_int, ctypes.c_float, ctypes.c_float,
        ]
        L.sv_nvfp4_gqa_v5_decode_cpu.restype = ctypes.c_int
        L.sv_cuda_nvfp4_gqa_v5_decode_devptr.argtypes = [
            c_u64, c_u64, c_u64, c_u64, c_u64, c_u64, c_u64, c_u64, c_u64,
            c_sz, c_sz, c_sz, c_sz, c_sz, c_sz, ctypes.c_int, ctypes.c_float, ctypes.c_float, c_u64,
        ]
        L.sv_cuda_nvfp4_gqa_v5_decode_devptr.restype = ctypes.c_int

        L.sv_d4_4d4star_pack_cpu.argtypes = [c_f32p, c_u8p, c_sz]
        L.sv_d4_4d4star_pack_cpu.restype = ctypes.c_int
        L.sv_dequant_d4_4d4star_h64_rows_cpu.argtypes = [c_u8p, c_f32p, c_sz, c_sz]
        L.sv_dequant_d4_4d4star_h64_rows_cpu.restype = ctypes.c_int
        L.sv_gemv_d4_4d4star_h64_cpu.argtypes = [c_u8p, c_f32p, c_f32p, c_sz, c_sz]
        L.sv_gemv_d4_4d4star_h64_cpu.restype = ctypes.c_int
        L.sv_gemm_d4_4d4star_h64_cpu.argtypes = [c_u8p, c_f32p, c_f32p, c_sz, c_sz, c_sz]
        L.sv_gemm_d4_4d4star_h64_cpu.restype = ctypes.c_int
        L.sv_d4_shift256_h128_pack_cpu.argtypes = [c_f32p, c_u8p, c_sz]
        L.sv_d4_shift256_h128_pack_cpu.restype = ctypes.c_int
        L.sv_gemv_d4_shift256_h128_cpu.argtypes = [c_u8p, c_f32p, c_f32p, c_sz, c_sz]
        L.sv_gemv_d4_shift256_h128_cpu.restype = ctypes.c_int
        L.sv_cuda_linear_d4_4d4star_h64_devptr.argtypes = [c_u64, c_u64, c_u64, c_u64, c_sz, c_sz, c_sz, c_u64]
        L.sv_cuda_linear_d4_4d4star_h64_devptr.restype = ctypes.c_int
        L.sv_cuda_linear_d4_shift256_h128_devptr.argtypes = [c_u64, c_u64, c_u64, c_u64, c_sz, c_sz, c_sz, c_u64]
        L.sv_cuda_linear_d4_shift256_h128_devptr.restype = ctypes.c_int

    def cpu_features(self) -> int:
        return int(self._lib.sv_cpu_features())

    def cuda_available(self) -> bool:
        return int(self._lib.sv_cuda_available()) == 1

    def open_slqw(self, path: Path) -> SlqwMmapHandle:
        return SlqwMmapHandle(self, path)

    def gemv_d4_shift256_h64_cpu(
        self, w_packed: bytes | bytearray | ctypes.c_void_p, x: Sequence[float] | array, M: int, K: int
    ) -> array:
        xa = _to_f32_array(x)
        require(len(xa) == K, "X_LEN", f"len(x)={len(xa)} != K={K}")
        ya = array("f", [0.0]) * M
        if isinstance(w_packed, ctypes.c_void_p):
            w_ptr, _keep = w_packed, None
        else:
            if M > 0 and K > 0 and (K % 64) == 0:
                exp_b = M * (K // 64) * 17
                require(len(w_packed) == exp_b, "W_LEN", f"len(w_packed)={len(w_packed)} != expected {exp_b}")
            w_ptr, _keep = _buf_ptr_u8(w_packed)
        rc = self._lib.sv_gemv_d4_shift256_h64_cpu(w_ptr, _buf_ptr_f32(xa), _buf_ptr_f32(ya), M, K)
        require(rc == SV_OK, f"D4_CPU_ERR_{rc}", f"sv_gemv_d4_shift256_h64_cpu failed rc={rc}")
        return ya

    def gemv_e8_h64_cpu(
        self,
        w_packed: bytes | bytearray | ctypes.c_void_p,
        x: Sequence[float] | array,
        M: int,
        K: int,
        *,
        apply_h64: bool = True,
    ) -> array:
        xa = _to_f32_array(x)
        require(len(xa) == K, "X_LEN", f"len(x)={len(xa)} != K={K}")
        ya = array("f", [0.0]) * M
        if isinstance(w_packed, ctypes.c_void_p):
            w_ptr, _keep = w_packed, None
        else:
            if M > 0 and K > 0 and (K % 64) == 0:
                exp_b = M * (K // 64) * 33
                require(len(w_packed) == exp_b, "W_LEN", f"len(w_packed)={len(w_packed)} != expected {exp_b}")
            w_ptr, _keep = _buf_ptr_u8(w_packed)
        rc = self._lib.sv_gemv_e8_h64_cpu(w_ptr, _buf_ptr_f32(xa), _buf_ptr_f32(ya), M, K, 1 if apply_h64 else 0)
        require(rc == SV_OK, f"E8_CPU_ERR_{rc}", f"sv_gemv_e8_h64_cpu failed rc={rc}")
        return ya

    def gemv_e8_ple_gl128_cpu(
        self,
        w_packed: bytes | bytearray | ctypes.c_void_p,
        gl_mats: Sequence[float] | array,
        x: Sequence[float] | array,
        M: int,
        K: int,
    ) -> array:
        ga = _to_f32_array(gl_mats)
        xa = _to_f32_array(x)
        require(len(xa) == K, "X_LEN", f"len(x)={len(xa)} != K={K}")
        if K > 0 and (K % 128) == 0:
            exp_gl = (K // 128) * 16384
            require(len(ga) == exp_gl, "GL128_LEN", f"len(gl_mats)={len(ga)} != expected {exp_gl}")
        ya = array("f", [0.0]) * M
        if isinstance(w_packed, ctypes.c_void_p):
            w_ptr, _keep = w_packed, None
        else:
            if M > 0 and K > 0 and (K % 64) == 0:
                exp_b = M * (K // 64) * 33
                require(len(w_packed) == exp_b, "W_LEN", f"len(w_packed)={len(w_packed)} != expected {exp_b}")
            w_ptr, _keep = _buf_ptr_u8(w_packed)
        rc = self._lib.sv_gemv_e8_ple_gl128_cpu(
            w_ptr, _buf_ptr_f32(ga), _buf_ptr_f32(xa), _buf_ptr_f32(ya), M, K
        )
        require(rc == SV_OK, f"GL128_CPU_ERR_{rc}", f"sv_gemv_e8_ple_gl128_cpu failed rc={rc}")
        return ya

    def tiled_lm_head_cpu(
        self,
        w_packed: bytes | bytearray | ctypes.c_void_p,
        codec_id: int,
        x: Sequence[float] | array,
        V: int,
        K: int,
        tile_rows: int = 8192,
        *,
        return_logits: bool = True,
    ) -> tuple[array | None, int, float]:
        require(codec_id in (CODEC_E8_H64, CODEC_E8_PLE_OFFLINE, CODEC_D4_SHIFT256_H64), "BAD_CODEC", str(codec_id))
        xa = _to_f32_array(x)
        require(len(xa) == K, "X_LEN", f"len(x)={len(xa)} != K={K}")
        ya = array("f", [0.0]) * V if return_logits else None
        y_ptr = _buf_ptr_f32(ya) if ya is not None else ctypes.POINTER(ctypes.c_float)()
        argmax = ctypes.c_int32(0)
        max_l = ctypes.c_float(0.0)
        if isinstance(w_packed, ctypes.c_void_p):
            w_ptr, _keep = w_packed, None
        else:
            if V > 0 and K > 0 and (K % 64) == 0:
                bpg = 17 if codec_id == CODEC_D4_SHIFT256_H64 else 33
                exp_b = V * (K // 64) * bpg
                require(len(w_packed) == exp_b, "W_LEN", f"len(w_packed)={len(w_packed)} != expected {exp_b}")
            w_ptr, _keep = _buf_ptr_u8(w_packed)
        rc = self._lib.sv_tiled_lm_head_cpu(
            w_ptr, ctypes.c_uint32(codec_id), _buf_ptr_f32(xa), y_ptr,
            V, K, tile_rows, ctypes.byref(argmax), ctypes.byref(max_l),
        )
        require(rc == SV_OK, f"LMHEAD_CPU_ERR_{rc}", f"sv_tiled_lm_head_cpu failed rc={rc}")
        return ya, int(argmax.value), float(max_l.value)

    def nvfp4_pack_cpu(self, x: Sequence[float] | array, n_vecs: int, hd: int) -> tuple[bytes, bytes]:
        xa = _to_f32_array(x)
        require(len(xa) == n_vecs * hd, "NVFP4_LEN", "input len mismatch")
        q_buf = bytearray(n_vecs * (hd // 2))
        sc_buf = bytearray(n_vecs * (hd // 16))
        q_ptr, _kq = _buf_ptr_u8(q_buf)
        sc_ptr, _ks = _buf_ptr_u8(sc_buf)
        rc = self._lib.sv_nvfp4_pack_cpu(_buf_ptr_f32(xa), q_ptr, sc_ptr, n_vecs, hd)
        require(rc == SV_OK, f"NVFP4_PACK_ERR_{rc}", f"sv_nvfp4_pack_cpu failed rc={rc}")
        return bytes(q_buf), bytes(sc_buf)

    def nvfp4_unpack_cpu(self, q_u8: bytes, sc_u8: bytes, n_vecs: int, hd: int) -> array:
        require(n_vecs > 0 and hd > 0 and (hd % 16) == 0, "NVFP4_DIM", f"invalid dims n_vecs={n_vecs}, hd={hd}")
        require(len(q_u8) == n_vecs * (hd // 2), "NVFP4_Q_LEN", "q_u8 byte length mismatch")
        require(len(sc_u8) == n_vecs * (hd // 16), "NVFP4_SC_LEN", "sc_u8 byte length mismatch")
        out = array("f", [0.0]) * (n_vecs * hd)
        q_ptr, _kq = _buf_ptr_u8(q_u8)
        sc_ptr, _ks = _buf_ptr_u8(sc_u8)
        rc = self._lib.sv_nvfp4_unpack_cpu(q_ptr, sc_ptr, _buf_ptr_f32(out), n_vecs, hd)
        require(rc == SV_OK, f"NVFP4_UNPACK_ERR_{rc}", f"sv_nvfp4_unpack_cpu failed rc={rc}")
        return out

    def d4_shift256_pack_cpu(self, x: Sequence[float] | array, n_groups64: int) -> bytes:
        xa = _to_f32_array(x)
        require(len(xa) == n_groups64 * 64, "D4_PACK_LEN", "input len mismatch")
        out = bytearray(n_groups64 * 17)
        o_ptr, _ko = _buf_ptr_u8(out)
        rc = self._lib.sv_d4_shift256_pack_cpu(_buf_ptr_f32(xa), o_ptr, n_groups64)
        require(rc == SV_OK, f"D4_PACK_ERR_{rc}", f"sv_d4_shift256_pack_cpu failed rc={rc}")
        return bytes(out)

    def packed_q5_sparse_attn_cpu(
        self,
        q: Sequence[float] | array,
        q_idx: Sequence[float] | array,
        idx_k_blk4: bytes,
        k_q: bytes,
        k_sc: bytes,
        v_q: bytes,
        v_sc: bytes,
        *,
        T: int,
        n_q_heads: int,
        n_kv_heads: int,
        hd: int,
        idx_hd: int,
        top_k_blocks: int,
    ) -> tuple[array, list[int]]:
        require(
            T > 0 and (T % 4) == 0 and n_q_heads > 0 and n_kv_heads > 0
            and (n_q_heads % n_kv_heads) == 0 and hd > 0 and (hd % 16) == 0
            and idx_hd > 0 and (idx_hd % 64) == 0 and top_k_blocks > 0,
            "Q5_DIM",
            "invalid packed_q5 sparse attention dims",
        )
        qa = _to_f32_array(q)
        qia = _to_f32_array(q_idx)
        require(len(qa) == n_q_heads * hd, "Q5_Q_LEN", "q length mismatch")
        require(len(qia) == idx_hd, "Q5_QIDX_LEN", "q_idx length mismatch")
        require(len(idx_k_blk4) == (T // 4) * (idx_hd // 64) * 17, "Q5_IDXK_LEN", "idx_k_blk4 length mismatch")
        exp_q_b = T * n_kv_heads * (hd // 2)
        exp_sc_b = T * n_kv_heads * (hd // 16)
        require(len(k_q) == exp_q_b and len(v_q) == exp_q_b, "Q5_KVQ_LEN", "k_q/v_q length mismatch")
        require(len(k_sc) == exp_sc_b and len(v_sc) == exp_sc_b, "Q5_KVSC_LEN", "k_sc/v_sc length mismatch")
        out = array("f", [0.0]) * (n_q_heads * hd)
        k_sel = min(top_k_blocks, T // 4)
        sel = array("i", [0]) * k_sel
        sel_addr, _ = sel.buffer_info()
        p_idx, _k0 = _buf_ptr_u8(idx_k_blk4)
        p_kq, _k1 = _buf_ptr_u8(k_q)
        p_ksc, _k2 = _buf_ptr_u8(k_sc)
        p_vq, _k3 = _buf_ptr_u8(v_q)
        p_vsc, _k4 = _buf_ptr_u8(v_sc)
        rc = self._lib.sv_packed_q5_sparse_attn_cpu(
            _buf_ptr_f32(qa), _buf_ptr_f32(qia), p_idx, p_kq, p_ksc, p_vq, p_vsc,
            _buf_ptr_f32(out), ctypes.cast(sel_addr, ctypes.POINTER(ctypes.c_int32)),
            T, n_q_heads, n_kv_heads, hd, idx_hd, top_k_blocks,
        )
        require(rc == SV_OK, f"Q5_ATTN_CPU_ERR_{rc}", f"sv_packed_q5_sparse_attn_cpu failed rc={rc}")
        return out, list(sel)

    @staticmethod
    def _require_u32(val: Any, code: str, name: str) -> int:
        v = require_exact_int(val, code, name)
        require(0 <= v <= 0xFFFFFFFF, "C2_UINT32_RANGE", f"{name}={v} out of uint32 range [0, 2^32-1]")
        return v

    def causal_endocrine_step_c11(
        self,
        params: dict[str, int],
        state: dict[str, int],
        inp: dict[str, int],
    ) -> dict[str, int]:
        cp = SvEndocrineParams(
            decay_alpha=self._require_u32(params["decay_alpha"], "C2_INT", "decay_alpha"),
            h_max=self._require_u32(params["h_max"], "C2_INT", "h_max"),
            b_min=self._require_u32(params["b_min"], "C2_INT", "b_min"),
            alarm_theta=self._require_u32(params["alarm_theta"], "C2_INT", "alarm_theta"),
            rho_step=self._require_u32(params["rho_step"], "C2_INT", "rho_step"),
            rho_max=self._require_u32(params["rho_max"], "C2_INT", "rho_max"),
            c_base=self._require_u32(params["c_base"], "C2_INT", "c_base"),
            c_safe=self._require_u32(params["c_safe"], "C2_INT", "c_safe"),
        )
        cs = SvEndocrineState(
            h_tonic=self._require_u32(state["h_tonic"], "C2_INT", "h_tonic"),
            h_phasic=self._require_u32(state["h_phasic"], "C2_INT", "h_phasic"),
            lora_norm=self._require_u32(state["lora_norm"], "C2_INT", "lora_norm"),
        )
        ci = SvTelemetryInput(
            surprise=self._require_u32(inp["surprise"], "C2_INT", "surprise"),
            headroom=self._require_u32(inp["headroom"], "C2_INT", "headroom"),
            alarm=self._require_u32(inp["alarm"], "C2_INT", "alarm"),
            req_pathway=self._require_u32(inp["req_pathway"], "C2_INT", "req_pathway"),
            center1_reward=self._require_u32(inp["center1_reward"], "C2_INT", "center1_reward"),
        )
        co = SvEndocrineStepOut()
        self._lib.sv_causal_endocrine_step_c11(
            ctypes.byref(cp), ctypes.byref(cs), ctypes.byref(ci), ctypes.byref(co)
        )
        return {
            "h_tonic": int(co.next_state.h_tonic),
            "h_phasic": int(co.next_state.h_phasic),
            "lora_norm": int(co.next_state.lora_norm),
            "g_somatic": int(co.g_somatic),
            "g_safe": int(co.g_safe),
            "g_plast": int(co.g_plast),
            "g_risky": int(co.g_risky),
            "lora_delta": int(co.lora_delta),
        }

    def detreduce_sum_i64(self, vals: Sequence[int]) -> int:
        """Exact-integer DetReduce via C11 two's-complement sum, guarded against int64 sum wrap.

        C11 `sv_detreduce_sum_i64_c11` accumulates mod 2^64 (0-bit permutation invariance for all
        int64 arrays). Enforcing sum(vals) in [-2^63, 2^63-1] guarantees exact Z parity with Python/Lean.
        """
        if not vals:
            return 0
        checked: list[int] = []
        lo_i64 = -(1 << 63)
        hi_i64 = (1 << 63) - 1
        exact_sum = 0
        for v in vals:
            iv = require_exact_int(v, "DETRED_INT", "val")
            require(lo_i64 <= iv <= hi_i64, "DETRED_INT64_RANGE", f"val={iv} out of int64 range")
            checked.append(iv)
            exact_sum += iv
        require(
            lo_i64 <= exact_sum <= hi_i64,
            "DETRED_INT64_OVERFLOW",
            f"sum={exact_sum} overflows signed int64 (C11 wraps mod 2^64)",
        )
        c_arr = (ctypes.c_int64 * len(checked))(*checked)
        return int(self._lib.sv_detreduce_sum_i64_c11(c_arr, len(checked)))

    # --- CUDA sm_86 methods ---
    def gemv_d4_shift256_h64_cuda(
        self,
        w_packed: bytes | bytearray | ctypes.c_void_p,
        x: Sequence[float] | array,
        M: int,
        K: int,
        *,
        iters: int = 10,
    ) -> tuple[array, float]:
        xa = _to_f32_array(x)
        require(len(xa) == K, "X_LEN", f"len(x)={len(xa)} != K={K}")
        ya = array("f", [0.0]) * M
        ms = ctypes.c_double(0.0)
        if isinstance(w_packed, ctypes.c_void_p):
            w_ptr, _keep = w_packed, None
        else:
            if M > 0 and K > 0 and (K % 64) == 0:
                exp_b = M * (K // 64) * 17
                require(len(w_packed) == exp_b, "W_LEN", f"len(w_packed)={len(w_packed)} != expected {exp_b}")
            w_ptr, _keep = _buf_ptr_u8(w_packed)
        rc = self._lib.sv_gemv_d4_shift256_h64_cuda(
            w_ptr, _buf_ptr_f32(xa), _buf_ptr_f32(ya), M, K, iters, ctypes.byref(ms)
        )
        require(rc == SV_OK, f"D4_CUDA_ERR_{rc}", f"sv_gemv_d4_shift256_h64_cuda failed rc={rc}")
        return ya, float(ms.value)

    def gemv_e8_h64_cuda(
        self,
        w_packed: bytes | bytearray | ctypes.c_void_p,
        x: Sequence[float] | array,
        M: int,
        K: int,
        *,
        apply_h64: bool = True,
        iters: int = 10,
    ) -> tuple[array, float]:
        xa = _to_f32_array(x)
        require(len(xa) == K, "X_LEN", f"len(x)={len(xa)} != K={K}")
        ya = array("f", [0.0]) * M
        ms = ctypes.c_double(0.0)
        if isinstance(w_packed, ctypes.c_void_p):
            w_ptr, _keep = w_packed, None
        else:
            if M > 0 and K > 0 and (K % 64) == 0:
                exp_b = M * (K // 64) * 33
                require(len(w_packed) == exp_b, "W_LEN", f"len(w_packed)={len(w_packed)} != expected {exp_b}")
            w_ptr, _keep = _buf_ptr_u8(w_packed)
        rc = self._lib.sv_gemv_e8_h64_cuda(
            w_ptr, _buf_ptr_f32(xa), _buf_ptr_f32(ya), M, K, 1 if apply_h64 else 0, iters, ctypes.byref(ms)
        )
        require(rc == SV_OK, f"E8_CUDA_ERR_{rc}", f"sv_gemv_e8_h64_cuda failed rc={rc}")
        return ya, float(ms.value)

    def gemv_e8_ple_gl128_cuda(
        self,
        w_packed: bytes | bytearray | ctypes.c_void_p,
        gl_mats: Sequence[float] | array,
        x: Sequence[float] | array,
        M: int,
        K: int,
        *,
        iters: int = 10,
    ) -> tuple[array, float]:
        ga = _to_f32_array(gl_mats)
        xa = _to_f32_array(x)
        require(len(xa) == K, "X_LEN", f"len(x)={len(xa)} != K={K}")
        if K > 0 and (K % 128) == 0:
            exp_gl = (K // 128) * 16384
            require(len(ga) == exp_gl, "GL128_LEN", f"len(gl_mats)={len(ga)} != expected {exp_gl}")
        ya = array("f", [0.0]) * M
        ms = ctypes.c_double(0.0)
        if isinstance(w_packed, ctypes.c_void_p):
            w_ptr, _keep = w_packed, None
        else:
            if M > 0 and K > 0 and (K % 64) == 0:
                exp_b = M * (K // 64) * 33
                require(len(w_packed) == exp_b, "W_LEN", f"len(w_packed)={len(w_packed)} != expected {exp_b}")
            w_ptr, _keep = _buf_ptr_u8(w_packed)
        rc = self._lib.sv_gemv_e8_ple_gl128_cuda(
            w_ptr, _buf_ptr_f32(ga), _buf_ptr_f32(xa), _buf_ptr_f32(ya), M, K, iters, ctypes.byref(ms)
        )
        require(rc == SV_OK, f"GL128_CUDA_ERR_{rc}", f"sv_gemv_e8_ple_gl128_cuda failed rc={rc}")
        return ya, float(ms.value)

    def tiled_lm_head_cuda(
        self,
        w_packed: bytes | bytearray | ctypes.c_void_p,
        codec_id: int,
        x: Sequence[float] | array,
        V: int,
        K: int,
        tile_rows: int = 8192,
        *,
        return_logits: bool = True,
        iters: int = 5,
    ) -> tuple[array | None, int, float, float]:
        require(codec_id in (CODEC_E8_H64, CODEC_E8_PLE_OFFLINE, CODEC_D4_SHIFT256_H64), "BAD_CODEC", str(codec_id))
        xa = _to_f32_array(x)
        require(len(xa) == K, "X_LEN", f"len(x)={len(xa)} != K={K}")
        ya = array("f", [0.0]) * V if return_logits else None
        y_ptr = _buf_ptr_f32(ya) if ya is not None else ctypes.POINTER(ctypes.c_float)()
        argmax = ctypes.c_int32(0)
        max_l = ctypes.c_float(0.0)
        ms = ctypes.c_double(0.0)
        if isinstance(w_packed, ctypes.c_void_p):
            w_ptr, _keep = w_packed, None
        else:
            if V > 0 and K > 0 and (K % 64) == 0:
                bpg = 17 if codec_id == CODEC_D4_SHIFT256_H64 else 33
                exp_b = V * (K // 64) * bpg
                require(len(w_packed) == exp_b, "W_LEN", f"len(w_packed)={len(w_packed)} != expected {exp_b}")
            w_ptr, _keep = _buf_ptr_u8(w_packed)
        rc = self._lib.sv_tiled_lm_head_cuda(
            w_ptr, ctypes.c_uint32(codec_id), _buf_ptr_f32(xa), y_ptr,
            V, K, tile_rows, ctypes.byref(argmax), ctypes.byref(max_l), iters, ctypes.byref(ms),
        )
        require(rc == SV_OK, f"LMHEAD_CUDA_ERR_{rc}", f"sv_tiled_lm_head_cuda failed rc={rc}")
        return ya, int(argmax.value), float(max_l.value), float(ms.value)

    def packed_q5_sparse_attn_cuda(
        self,
        q: Sequence[float] | array,
        q_idx: Sequence[float] | array,
        idx_k_blk4: bytes,
        k_q: bytes,
        k_sc: bytes,
        v_q: bytes,
        v_sc: bytes,
        *,
        T: int,
        n_q_heads: int,
        n_kv_heads: int,
        hd: int,
        idx_hd: int,
        top_k_blocks: int,
        iters: int = 10,
    ) -> tuple[array, list[int], float]:
        require(
            T > 0 and (T % 4) == 0 and n_q_heads > 0 and n_kv_heads > 0
            and (n_q_heads % n_kv_heads) == 0 and hd > 0 and (hd % 16) == 0
            and idx_hd > 0 and (idx_hd % 64) == 0 and top_k_blocks > 0,
            "Q5_DIM",
            "invalid packed_q5 sparse attention dims",
        )
        qa = _to_f32_array(q)
        qia = _to_f32_array(q_idx)
        require(len(qa) == n_q_heads * hd, "Q5_Q_LEN", "q length mismatch")
        require(len(qia) == idx_hd, "Q5_QIDX_LEN", "q_idx length mismatch")
        require(len(idx_k_blk4) == (T // 4) * (idx_hd // 64) * 17, "Q5_IDXK_LEN", "idx_k_blk4 length mismatch")
        exp_q_b = T * n_kv_heads * (hd // 2)
        exp_sc_b = T * n_kv_heads * (hd // 16)
        require(len(k_q) == exp_q_b and len(v_q) == exp_q_b, "Q5_KVQ_LEN", "k_q/v_q length mismatch")
        require(len(k_sc) == exp_sc_b and len(v_sc) == exp_sc_b, "Q5_KVSC_LEN", "k_sc/v_sc length mismatch")
        out = array("f", [0.0]) * (n_q_heads * hd)
        k_sel = min(top_k_blocks, T // 4)
        sel = array("i", [0]) * k_sel
        sel_addr, _ = sel.buffer_info()
        ms = ctypes.c_double(0.0)
        p_idx, _k0 = _buf_ptr_u8(idx_k_blk4)
        p_kq, _k1 = _buf_ptr_u8(k_q)
        p_ksc, _k2 = _buf_ptr_u8(k_sc)
        p_vq, _k3 = _buf_ptr_u8(v_q)
        p_vsc, _k4 = _buf_ptr_u8(v_sc)
        rc = self._lib.sv_packed_q5_sparse_attn_cuda(
            _buf_ptr_f32(qa), _buf_ptr_f32(qia), p_idx, p_kq, p_ksc, p_vq, p_vsc,
            _buf_ptr_f32(out), ctypes.cast(sel_addr, ctypes.POINTER(ctypes.c_int32)),
            T, n_q_heads, n_kv_heads, hd, idx_hd, top_k_blocks, iters, ctypes.byref(ms),
        )
        require(rc == SV_OK, f"Q5_ATTN_CUDA_ERR_{rc}", f"sv_packed_q5_sparse_attn_cuda failed rc={rc}")
        return out, list(sel), float(ms.value)

    def cuda_soak_burst(self, n_elems: int = 4 * 1024 * 1024, inner_iters: int = 4000) -> float:
        ms = ctypes.c_double(0.0)
        rc = self._lib.sv_cuda_soak_burst(n_elems, inner_iters, ctypes.byref(ms))
        require(rc == SV_OK, f"CUDA_SOAK_ERR_{rc}", f"sv_cuda_soak_burst failed rc={rc}")
        return float(ms.value)

    def cuda_mem_info(self) -> tuple[int, int]:
        free_b = ctypes.c_uint64(0)
        total_b = ctypes.c_uint64(0)
        rc = self._lib.sv_cuda_mem_info(ctypes.byref(free_b), ctypes.byref(total_b))
        require(rc == SV_OK, f"CUDA_MEM_ERR_{rc}", f"sv_cuda_mem_info failed rc={rc}")
        return int(free_b.value), int(total_b.value)

    def cuda_reset(self) -> None:
        rc = self._lib.sv_cuda_reset()
        require(rc == SV_OK, f"CUDA_RESET_ERR_{rc}", f"sv_cuda_reset failed rc={rc}")

    # --- High-speed raw-pointer C11 CPU & CUDA sm_86 runtime bindings ---

    def validate_mxfp8_scales_ptr(self, w_ptr: ctypes.c_void_p | int, n_groups: int) -> None:
        ptr = w_ptr if isinstance(w_ptr, ctypes.c_void_p) else ctypes.c_void_p(w_ptr)
        rc = self._lib.sv_validate_mxfp8_scales_cpu(ptr, n_groups)
        require(rc == SV_OK, f"MXFP8_SCALE_ERR_{rc}", f"MXFP8 UE8M0 scale validation failed rc={rc}")

    def validate_fp8_scales_ptr(
        self, w_ptr: ctypes.c_void_p | int | bytes | bytearray, n_groups: int, group_stride: int
    ) -> None:
        if isinstance(w_ptr, (bytes, bytearray)):
            if n_groups > 0 and group_stride > 0:
                exp_b = n_groups * group_stride
                require(len(w_ptr) >= exp_b, "W_LEN", f"len(w_ptr)={len(w_ptr)} < expected {exp_b}")
            ptr, _keep = _buf_ptr_u8(w_ptr)
        else:
            ptr = w_ptr if isinstance(w_ptr, ctypes.c_void_p) else ctypes.c_void_p(w_ptr)
            _keep = None
        rc = self._lib.sv_validate_fp8_scales_cpu(ptr, n_groups, group_stride)
        require(rc == SV_OK, f"FP8_SCALE_ERR_{rc}", f"FP8 E4M3FN scale validation failed rc={rc}")

    def gemv_mxfp8_g32_cpu(
        self, w_packed: bytes | bytearray | ctypes.c_void_p, x: Sequence[float] | array, M: int, K: int
    ) -> array:
        xa = _to_f32_array(x)
        require(len(xa) == K, "X_LEN", f"len(x)={len(xa)} != K={K}")
        ya = array("f", [0.0]) * M
        if isinstance(w_packed, ctypes.c_void_p):
            w_ptr, _keep = w_packed, None
        else:
            if M > 0 and K > 0 and (K % 32) == 0:
                exp_b = M * (K // 32) * 33
                require(len(w_packed) == exp_b, "W_LEN", f"len(w_packed)={len(w_packed)} != expected {exp_b}")
            w_ptr, _keep = _buf_ptr_u8(w_packed)
        rc = self._lib.sv_gemv_mxfp8_g32_cpu(w_ptr, _buf_ptr_f32(xa), _buf_ptr_f32(ya), M, K)
        require(rc == SV_OK, f"MXFP8_CPU_ERR_{rc}", f"sv_gemv_mxfp8_g32_cpu failed rc={rc}")
        return ya

    def gemm_mxfp8_g32_cpu_ptrs(
        self, w_ptr: int, x_ptr: int, y_ptr: int, B: int, M: int, K: int
    ) -> None:
        rc = self._lib.sv_gemm_mxfp8_g32_cpu(
            ctypes.c_void_p(w_ptr),
            ctypes.cast(x_ptr, ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(y_ptr, ctypes.POINTER(ctypes.c_float)),
            B, M, K,
        )
        require(rc == SV_OK, f"MXFP8_CPU_ERR_{rc}", f"sv_gemm_mxfp8_g32_cpu failed rc={rc}")

    def gemm_e8_h64_cpu_ptrs(
        self, w_ptr: int, x_ptr: int, y_ptr: int, B: int, M: int, K: int, *, apply_h64: bool = True
    ) -> None:
        rc = self._lib.sv_gemm_e8_h64_cpu(
            ctypes.c_void_p(w_ptr),
            ctypes.cast(x_ptr, ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(y_ptr, ctypes.POINTER(ctypes.c_float)),
            B, M, K, 1 if apply_h64 else 0,
        )
        require(rc == SV_OK, f"E8_CPU_ERR_{rc}", f"sv_gemm_e8_h64_cpu failed rc={rc}")

    def gemm_d4_shift256_h64_cpu_ptrs(
        self, w_ptr: int, x_ptr: int, y_ptr: int, B: int, M: int, K: int
    ) -> None:
        rc = self._lib.sv_gemm_d4_shift256_h64_cpu(
            ctypes.c_void_p(w_ptr),
            ctypes.cast(x_ptr, ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(y_ptr, ctypes.POINTER(ctypes.c_float)),
            B, M, K,
        )
        require(rc == SV_OK, f"D4_CPU_ERR_{rc}", f"sv_gemm_d4_shift256_h64_cpu failed rc={rc}")

    def gather_embed_mxfp8_cpu(
        self,
        mm: SlqwMmapHandle,
        table_offset: int,
        vocab_size: int,
        dim: int,
        token_ids_ptr: int,
        n_tokens: int,
        out_ptr: int,
    ) -> None:
        require(mm._open, "SLQW_CLOSED", "mmap handle is closed")
        rc = self._lib.sv_gather_embed_mxfp8_cpu(
            ctypes.byref(mm._mm),
            table_offset,
            vocab_size,
            dim,
            ctypes.cast(token_ids_ptr, ctypes.POINTER(ctypes.c_int64)),
            n_tokens,
            ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_float)),
        )
        require(rc == SV_OK, f"EMBED_GATHER_ERR_{rc}", f"sv_gather_embed_mxfp8_cpu failed rc={rc}")

    def gather_ple_d4_cpu(
        self,
        mm: SlqwMmapHandle,
        shard_offsets_arr: Any,
        n_shards: int,
        rows_per_shard: int,
        total_rows: int,
        head_dim: int,
        row_ids_ptr: int,
        n_rows: int,
        out_ptr: int,
    ) -> None:
        require(mm._open, "SLQW_CLOSED", "mmap handle is closed")
        rc = self._lib.sv_gather_ple_d4_cpu(
            ctypes.byref(mm._mm),
            shard_offsets_arr,
            n_shards,
            rows_per_shard,
            total_rows,
            head_dim,
            ctypes.cast(row_ids_ptr, ctypes.POINTER(ctypes.c_int64)),
            n_rows,
            ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_float)),
        )
        require(rc == SV_OK, f"PLE_GATHER_ERR_{rc}", f"sv_gather_ple_d4_cpu failed rc={rc}")

    def rms_norm_cpu_ptrs(
        self,
        x_ptr: int,
        w_ptr: int,
        out_ptr: int,
        n_rows: int,
        dim: int,
        group_size: int,
        eps: float,
        *,
        add_one: bool = True,
    ) -> None:
        rc = self._lib.sv_rms_norm_cpu(
            ctypes.cast(x_ptr, ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(w_ptr, ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_float)),
            n_rows, dim, group_size, float(eps), 1 if add_one else 0,
        )
        require(rc == SV_OK, f"RMSNORM_CPU_ERR_{rc}", f"sv_rms_norm_cpu failed rc={rc}")

    def silu_mul_cpu_ptrs(self, gate_ptr: int, up_ptr: int, out_ptr: int, n: int) -> None:
        rc = self._lib.sv_silu_mul_cpu(
            ctypes.cast(gate_ptr, ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(up_ptr, ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_float)),
            n,
        )
        require(rc == SV_OK, f"SILUMUL_CPU_ERR_{rc}", f"sv_silu_mul_cpu failed rc={rc}")

    def silu_mul_chunked_cpu_ptrs(self, gu_ptr: int, out_ptr: int, n_rows: int, interm: int) -> None:
        rc = self._lib.sv_silu_mul_chunked_cpu(
            ctypes.cast(gu_ptr, ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_float)),
            n_rows, interm,
        )
        require(rc == SV_OK, f"SILUMUL_CHK_CPU_ERR_{rc}", f"sv_silu_mul_chunked_cpu failed rc={rc}")

    def rope_apply_bh_cpu_ptrs(
        self, x_ptr: int, cos_ptr: int, sin_ptr: int, B: int, H: int, S: int, head_dim: int, rot_dim: int
    ) -> None:
        rc = self._lib.sv_rope_apply_bh_cpu(
            ctypes.cast(x_ptr, ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(cos_ptr, ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(sin_ptr, ctypes.POINTER(ctypes.c_float)),
            B, H, S, head_dim, rot_dim,
        )
        require(rc == SV_OK, f"ROPE_CPU_ERR_{rc}", f"sv_rope_apply_bh_cpu failed rc={rc}")

    def moe_cold_experts_d4_cpu(
        self,
        mm: SlqwMmapHandle,
        gu_base_off: int,
        gu_bpe: int,
        dn_base_off: int,
        dn_bpe: int,
        num_experts_total: int,
        expert_ids_arr: Any,
        expert_weights_arr: Any,
        n_experts: int,
        x_ptr: int,
        out_ptr: int,
        hdim: int,
        interm: int,
    ) -> None:
        require(mm._open, "SLQW_CLOSED", "mmap handle is closed")
        rc = self._lib.sv_moe_cold_experts_d4_cpu(
            ctypes.byref(mm._mm),
            gu_base_off, gu_bpe, dn_base_off, dn_bpe, num_experts_total,
            expert_ids_arr, expert_weights_arr, n_experts,
            ctypes.cast(x_ptr, ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_float)),
            hdim, interm,
        )
        require(rc == SV_OK, f"MOE_COLD_CPU_ERR_{rc}", f"sv_moe_cold_experts_d4_cpu failed rc={rc}")

    def moe_single_expert_batch_d4_cpu(
        self,
        mm: SlqwMmapHandle,
        gu_off: int,
        gu_bpe: int,
        dn_off: int,
        dn_bpe: int,
        x_batch_ptr: int,
        weights_batch_ptr: int,
        out_batch_ptr: int,
        n_tok: int,
        hdim: int,
        interm: int,
    ) -> None:
        require(mm._open, "SLQW_CLOSED", "mmap handle is closed")
        rc = self._lib.sv_moe_single_expert_batch_d4_cpu(
            ctypes.byref(mm._mm),
            gu_off, gu_bpe, dn_off, dn_bpe,
            ctypes.cast(x_batch_ptr, ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(weights_batch_ptr, ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(out_batch_ptr, ctypes.POINTER(ctypes.c_float)),
            n_tok, hdim, interm,
        )
        require(rc == SV_OK, f"MOE_COLD_BATCH_ERR_{rc}", f"sv_moe_single_expert_batch_d4_cpu failed rc={rc}")

    def cuda_fwht64_devptr(self, x_in_dp: int, x_out_dp: int, n_blocks: int, stream_ptr: int = 0) -> None:
        rc = self._lib.sv_cuda_fwht64_devptr(x_in_dp, x_out_dp, n_blocks, stream_ptr)
        require(rc == SV_OK, f"FWHT_CUDA_ERR_{rc}", f"sv_cuda_fwht64_devptr failed rc={rc}")

    def cuda_gemm_e8_on_xrot_devptr(
        self, w_dp: int, x_rot_dp: int, y_dp: int, B: int, M: int, K: int, stream_ptr: int = 0
    ) -> None:
        rc = self._lib.sv_cuda_gemm_e8_on_xrot_devptr(w_dp, x_rot_dp, y_dp, B, M, K, stream_ptr)
        require(rc == SV_OK, f"E8_XROT_CUDA_ERR_{rc}", f"sv_cuda_gemm_e8_on_xrot_devptr failed rc={rc}")

    def cuda_linear_e8_h64_devptr(
        self,
        w_dp: int,
        x_dp: int,
        x_rot_dp: int,
        y_dp: int,
        B: int,
        M: int,
        K: int,
        *,
        apply_h64: bool = True,
        stream_ptr: int = 0,
    ) -> None:
        rc = self._lib.sv_cuda_linear_e8_h64_devptr(
            w_dp, x_dp, x_rot_dp, y_dp, B, M, K, 1 if apply_h64 else 0, stream_ptr
        )
        require(rc == SV_OK, f"E8_LIN_CUDA_ERR_{rc}", f"sv_cuda_linear_e8_h64_devptr failed rc={rc}")

    def cuda_linear_d4_shift256_h64_devptr(
        self, w_dp: int, x_dp: int, x_rot_dp: int, y_dp: int, B: int, M: int, K: int, stream_ptr: int = 0
    ) -> None:
        rc = self._lib.sv_cuda_linear_d4_shift256_h64_devptr(w_dp, x_dp, x_rot_dp, y_dp, B, M, K, stream_ptr)
        require(rc == SV_OK, f"D4_LIN_CUDA_ERR_{rc}", f"sv_cuda_linear_d4_shift256_h64_devptr failed rc={rc}")

    def cuda_linear_mxfp8_g32_devptr(
        self, w_dp: int, x_dp: int, y_dp: int, B: int, M: int, K: int, stream_ptr: int = 0
    ) -> None:
        rc = self._lib.sv_cuda_linear_mxfp8_g32_devptr(w_dp, x_dp, y_dp, B, M, K, stream_ptr)
        require(rc == SV_OK, f"MXFP8_LIN_CUDA_ERR_{rc}", f"sv_cuda_linear_mxfp8_g32_devptr failed rc={rc}")

    def cuda_tiled_lm_head_devptr(
        self,
        w_dp: int,
        codec_id: int,
        x_dp: int,
        x_rot_dp: int,
        y_logits_dp: int,
        V: int,
        K: int,
        tile_rows: int = 8192,
        stream_ptr: int = 0,
    ) -> None:
        rc = self._lib.sv_cuda_tiled_lm_head_devptr(
            w_dp, ctypes.c_uint32(codec_id), x_dp, x_rot_dp, y_logits_dp, V, K, tile_rows, stream_ptr
        )
        require(rc == SV_OK, f"LMHEAD_DEV_CUDA_ERR_{rc}", f"sv_cuda_tiled_lm_head_devptr failed rc={rc}")

    def cuda_rms_norm_devptr(
        self,
        x_dp: int,
        w_dp: int,
        out_dp: int,
        n_rows: int,
        dim: int,
        group_size: int,
        eps: float,
        *,
        add_one: bool = True,
        stream_ptr: int = 0,
    ) -> None:
        rc = self._lib.sv_cuda_rms_norm_devptr(
            x_dp, w_dp, out_dp, n_rows, dim, group_size, float(eps), 1 if add_one else 0, stream_ptr
        )
        require(rc == SV_OK, f"RMSNORM_CUDA_ERR_{rc}", f"sv_cuda_rms_norm_devptr failed rc={rc}")

    def cuda_silu_mul_devptr(
        self, gate_dp: int, up_dp: int, out_dp: int, n: int, stream_ptr: int = 0
    ) -> None:
        rc = self._lib.sv_cuda_silu_mul_devptr(gate_dp, up_dp, out_dp, n, stream_ptr)
        require(rc == SV_OK, f"SILUMUL_CUDA_ERR_{rc}", f"sv_cuda_silu_mul_devptr failed rc={rc}")

    def cuda_silu_mul_chunked_devptr(
        self, gu_dp: int, out_dp: int, n_rows: int, interm: int, stream_ptr: int = 0
    ) -> None:
        rc = self._lib.sv_cuda_silu_mul_chunked_devptr(gu_dp, out_dp, n_rows, interm, stream_ptr)
        require(rc == SV_OK, f"SILUMUL_CHK_CUDA_ERR_{rc}", f"sv_cuda_silu_mul_chunked_devptr failed rc={rc}")

    def cuda_rope_apply_bh_devptr(
        self, x_dp: int, cos_dp: int, sin_dp: int, B: int, H: int, S: int, head_dim: int, rot_dim: int, stream_ptr: int = 0
    ) -> None:
        rc = self._lib.sv_cuda_rope_apply_bh_devptr(x_dp, cos_dp, sin_dp, B, H, S, head_dim, rot_dim, stream_ptr)
        require(rc == SV_OK, f"ROPE_CUDA_ERR_{rc}", f"sv_cuda_rope_apply_bh_devptr failed rc={rc}")

    def cuda_gdn_recurrent_step_devptr(
        self,
        q_dp: int,
        k_dp: int,
        v_dp: int,
        g_dp: int,
        beta_dp: int,
        state_dp: int,
        out_dp: int,
        B: int,
        nk: int,
        nv: int,
        dk: int,
        dv: int,
        stream_ptr: int = 0,
    ) -> None:
        rc = self._lib.sv_cuda_gdn_recurrent_step_devptr(
            q_dp, k_dp, v_dp, g_dp, beta_dp, state_dp, out_dp, B, nk, nv, dk, dv, stream_ptr
        )
        require(rc == SV_OK, f"GDN_CUDA_ERR_{rc}", f"sv_cuda_gdn_recurrent_step_devptr failed rc={rc}")

    def cuda_moe_hot_dispatch_d4_devptr(
        self,
        hot_gu_dp: int,
        hot_dn_dp: int,
        gu_bpe: int,
        dn_bpe: int,
        hot_slots_arr: Any,
        hot_weights_arr: Any,
        n_hot: int,
        n_hot_slots: int,
        x_rot_dp: int,
        scratch_gu_dp: int,
        scratch_h_dp: int,
        scratch_hrot_dp: int,
        out_dp: int,
        hdim: int,
        interm: int,
        stream_ptr: int = 0,
    ) -> None:
        rc = self._lib.sv_cuda_moe_hot_dispatch_d4_devptr(
            hot_gu_dp, hot_dn_dp, gu_bpe, dn_bpe, hot_slots_arr, hot_weights_arr, n_hot, n_hot_slots,
            x_rot_dp, scratch_gu_dp, scratch_h_dp, scratch_hrot_dp, out_dp, hdim, interm, stream_ptr,
        )
        require(rc == SV_OK, f"MOE_HOT_CUDA_ERR_{rc}", f"sv_cuda_moe_hot_dispatch_d4_devptr failed rc={rc}")

    def cuda_nvfp4_pack_devptr(
        self, x_dp: int, q_u8_dp: int, sc_u8_dp: int, n_vecs: int, hd: int, stream_ptr: int = 0
    ) -> None:
        rc = self._lib.sv_cuda_nvfp4_pack_devptr(x_dp, q_u8_dp, sc_u8_dp, n_vecs, hd, stream_ptr)
        require(rc == SV_OK, f"NVFP4_PACK_CUDA_ERR_{rc}", f"sv_cuda_nvfp4_pack_devptr failed rc={rc}")

    def cuda_nvfp4_gqa_decode_devptr(
        self,
        q_dp: int,
        k_q_dp: int,
        k_sc_dp: int,
        v_q_dp: int,
        v_sc_dp: int,
        sel_blocks_dp: int,
        out_dp: int,
        n_q_heads: int,
        n_kv_heads: int,
        hd: int,
        k_sel_blocks: int,
        tail_start: int,
        tail_len: int,
        stream_ptr: int = 0,
    ) -> None:
        rc = self._lib.sv_cuda_nvfp4_gqa_decode_devptr(
            q_dp, k_q_dp, k_sc_dp, v_q_dp, v_sc_dp, sel_blocks_dp, out_dp,
            n_q_heads, n_kv_heads, hd, k_sel_blocks, tail_start, tail_len, stream_ptr,
        )
        require(rc == SV_OK, f"NVFP4_GQA_CUDA_ERR_{rc}", f"sv_cuda_nvfp4_gqa_decode_devptr failed rc={rc}")

    # --- .slqw v5 Universal Adapters A1..A4 (C11 CPU + CUDA sm_86) ---

    def geglu_mul_cpu(self, gate: Sequence[float] | array, up: Sequence[float] | array) -> array:
        ga, ua = _to_f32_array(gate), _to_f32_array(up)
        require(len(ga) == len(ua) and len(ga) > 0, "A1_LEN", "gate/up length mismatch")
        oa = array("f", [0.0]) * len(ga)
        rc = self._lib.sv_geglu_mul_cpu(_buf_ptr_f32(ga), _buf_ptr_f32(ua), _buf_ptr_f32(oa), len(ga))
        require(rc == SV_OK, f"GEGLU_CPU_ERR_{rc}", f"sv_geglu_mul_cpu failed rc={rc}")
        return oa

    def relu2_cpu(self, x: Sequence[float] | array) -> array:
        xa = _to_f32_array(x)
        require(len(xa) > 0, "A1_LEN", "empty input")
        oa = array("f", [0.0]) * len(xa)
        rc = self._lib.sv_relu2_cpu(_buf_ptr_f32(xa), _buf_ptr_f32(oa), len(xa))
        require(rc == SV_OK, f"RELU2_CPU_ERR_{rc}", f"sv_relu2_cpu failed rc={rc}")
        return oa

    def clamped_swiglu_cpu(
        self,
        gate: Sequence[float] | array,
        up: Sequence[float] | array,
        n_rows: int,
        interm: int,
        *,
        gate_bias: Sequence[float] | array | None = None,
        up_bias: Sequence[float] | array | None = None,
        alpha: float = 1.702,
        limit: float = 7.0,
    ) -> array:
        ga, ua = _to_f32_array(gate), _to_f32_array(up)
        require(len(ga) == n_rows * interm and len(ua) == n_rows * interm, "A1_LEN", "gate/up size mismatch")
        gb = _to_f32_array(gate_bias) if gate_bias is not None else None
        ub = _to_f32_array(up_bias) if up_bias is not None else None
        if gb is not None:
            require(len(gb) == interm, "A1_LEN", "gate_bias len != interm")
        if ub is not None:
            require(len(ub) == interm, "A1_LEN", "up_bias len != interm")
        oa = array("f", [0.0]) * (n_rows * interm)
        null_fp = ctypes.POINTER(ctypes.c_float)()
        rc = self._lib.sv_clamped_swiglu_cpu(
            _buf_ptr_f32(ga), _buf_ptr_f32(ua),
            _buf_ptr_f32(gb) if gb is not None else null_fp,
            _buf_ptr_f32(ub) if ub is not None else null_fp,
            _buf_ptr_f32(oa), n_rows, interm, float(alpha), float(limit),
        )
        require(rc == SV_OK, f"CSWIGLU_CPU_ERR_{rc}", f"sv_clamped_swiglu_cpu failed rc={rc}")
        return oa

    def logit_softcap_cpu(self, x: Sequence[float] | array, cap: float) -> array:
        xa = _to_f32_array(x)
        require(len(xa) > 0, "A1_LEN", "empty input")
        oa = array("f", [0.0]) * len(xa)
        rc = self._lib.sv_logit_softcap_cpu(_buf_ptr_f32(xa), _buf_ptr_f32(oa), len(xa), float(cap))
        require(rc == SV_OK, f"SOFTCAP_CPU_ERR_{rc}", f"sv_logit_softcap_cpu failed rc={rc}")
        return oa

    def cuda_geglu_mul_devptr(self, gate_dp: int, up_dp: int, out_dp: int, n: int, stream_ptr: int = 0) -> None:
        rc = self._lib.sv_cuda_geglu_mul_devptr(gate_dp, up_dp, out_dp, n, stream_ptr)
        require(rc == SV_OK, f"GEGLU_CUDA_ERR_{rc}", f"sv_cuda_geglu_mul_devptr failed rc={rc}")

    def cuda_relu2_devptr(self, x_dp: int, out_dp: int, n: int, stream_ptr: int = 0) -> None:
        rc = self._lib.sv_cuda_relu2_devptr(x_dp, out_dp, n, stream_ptr)
        require(rc == SV_OK, f"RELU2_CUDA_ERR_{rc}", f"sv_cuda_relu2_devptr failed rc={rc}")

    def cuda_clamped_swiglu_devptr(
        self,
        gate_dp: int, up_dp: int, gate_bias_dp: int, up_bias_dp: int, out_dp: int,
        n_rows: int, interm: int, alpha: float = 1.702, limit: float = 7.0, stream_ptr: int = 0,
    ) -> None:
        rc = self._lib.sv_cuda_clamped_swiglu_devptr(
            gate_dp, up_dp, gate_bias_dp, up_bias_dp, out_dp, n_rows, interm, float(alpha), float(limit), stream_ptr
        )
        require(rc == SV_OK, f"CSWIGLU_CUDA_ERR_{rc}", f"sv_cuda_clamped_swiglu_devptr failed rc={rc}")

    def cuda_logit_softcap_devptr(self, x_dp: int, out_dp: int, n: int, cap: float, stream_ptr: int = 0) -> None:
        rc = self._lib.sv_cuda_logit_softcap_devptr(x_dp, out_dp, n, float(cap), stream_ptr)
        require(rc == SV_OK, f"SOFTCAP_CUDA_ERR_{rc}", f"sv_cuda_logit_softcap_devptr failed rc={rc}")

    def mamba2_recurrent_step_cpu(
        self,
        x: Sequence[float] | array,
        b_in: Sequence[float] | array,
        c_in: Sequence[float] | array,
        dt: Sequence[float] | array,
        a_diag: Sequence[float] | array,
        d_skip: Sequence[float] | array | None,
        state: Sequence[float] | array,
        *,
        B: int, H: int, ng: int, D: int, N: int,
    ) -> tuple[array, array]:
        xa, ba, ca = _to_f32_array(x), _to_f32_array(b_in), _to_f32_array(c_in)
        dta, aa = _to_f32_array(dt), _to_f32_array(a_diag)
        da = _to_f32_array(d_skip) if d_skip is not None else None
        sa = array("f", state)
        oa = array("f", [0.0]) * (B * H * D)
        require(len(xa) == B * H * D and len(ba) == B * ng * N and len(ca) == B * ng * N, "A2_LEN", "x/B/C len mismatch")
        require(len(dta) == B * H and len(aa) == H and len(sa) == B * H * D * N, "A2_LEN", "dt/A/state len mismatch")
        if da is not None:
            require(len(da) == H, "A2_LEN", "d_skip len mismatch")
        null_fp = ctypes.POINTER(ctypes.c_float)()
        rc = self._lib.sv_mamba2_recurrent_step_cpu(
            _buf_ptr_f32(xa), _buf_ptr_f32(ba), _buf_ptr_f32(ca), _buf_ptr_f32(dta), _buf_ptr_f32(aa),
            _buf_ptr_f32(da) if da is not None else null_fp,
            _buf_ptr_f32(sa), _buf_ptr_f32(oa), B, H, ng, D, N,
        )
        require(rc == SV_OK, f"MAMBA2_CPU_ERR_{rc}", f"sv_mamba2_recurrent_step_cpu failed rc={rc}")
        return oa, sa

    def cuda_mamba2_recurrent_step_devptr(
        self,
        x_dp: int, b_dp: int, c_dp: int, dt_dp: int, a_dp: int, d_skip_dp: int,
        state_dp: int, out_dp: int, B: int, H: int, ng: int, D: int, N: int, stream_ptr: int = 0,
    ) -> None:
        rc = self._lib.sv_cuda_mamba2_recurrent_step_devptr(
            x_dp, b_dp, c_dp, dt_dp, a_dp, d_skip_dp, state_dp, out_dp, B, H, ng, D, N, stream_ptr
        )
        require(rc == SV_OK, f"MAMBA2_CUDA_ERR_{rc}", f"sv_cuda_mamba2_recurrent_step_devptr failed rc={rc}")

    def nvfp4_gqa_v5_decode_cpu(
        self,
        q: Sequence[float] | array,
        k_q: bytes, k_sc: bytes,
        v_q: bytes | None, v_sc: bytes | None,
        *,
        n_q_heads: int, n_kv_heads: int, hd: int,
        start_pos: int, seq_len: int, kv_ring_cap: int = 0,
        k_eq_v: bool = False,
        k_bias: Sequence[float] | array | None = None,
        attn_sinks: Sequence[float] | array | None = None,
        rel_pos_bias: Sequence[float] | array | None = None,
        attn_scale: float | None = None,
        logit_softcap: float = 0.0,
    ) -> array:
        import math as _math
        nq = require_exact_int(n_q_heads, "A3_BAD_INT", "n_q_heads")
        nkv = require_exact_int(n_kv_heads, "A3_BAD_INT", "n_kv_heads")
        hdim = require_exact_int(hd, "A3_BAD_INT", "hd")
        spos = require_exact_int(start_pos, "A3_BAD_INT", "start_pos")
        slen = require_exact_int(seq_len, "A3_BAD_INT", "seq_len")
        rcap = require_exact_int(kv_ring_cap, "A3_BAD_INT", "kv_ring_cap")
        require(nq > 0 and nkv > 0 and (nq % nkv) == 0, "A3_DIM", "invalid GQA head counts")
        require(hdim > 0 and (hdim % 16) == 0 and hdim <= 1024, "A3_DIM", f"invalid hd={hdim}")
        require(spos >= 0 and slen > 0 and rcap >= 0, "A3_DIM", "start_pos/kv_ring_cap must be >= 0 and seq_len > 0")
        require(not (rcap > 0 and slen > rcap), "A3_RING_OVERFLOW", f"seq_len={slen} > kv_ring_cap={rcap}")
        min_slots = rcap if rcap > 0 else (spos + slen)
        min_q_bytes = min_slots * nkv * (hdim // 2)
        min_sc_bytes = min_slots * nkv * (hdim // 16)
        qa = _to_f32_array(q)
        require(len(qa) == nq * hdim, "A3_LEN", "q len mismatch")
        require(len(k_q) >= min_q_bytes, "A3_LEN", f"k_q len {len(k_q)} < required {min_q_bytes}")
        require(len(k_sc) >= min_sc_bytes, "A3_LEN", f"k_sc len {len(k_sc)} < required {min_sc_bytes}")
        if v_q is not None:
            require(len(v_q) >= min_q_bytes, "A3_LEN", f"v_q len {len(v_q)} < required {min_q_bytes}")
        if v_sc is not None:
            require(len(v_sc) >= min_sc_bytes, "A3_LEN", f"v_sc len {len(v_sc)} < required {min_sc_bytes}")
        kb = _to_f32_array(k_bias) if k_bias is not None else None
        if kb is not None:
            require(len(kb) == nkv * hdim, "A3_LEN", f"k_bias len {len(kb)} != {nkv * hdim}")
        sk = _to_f32_array(attn_sinks) if attn_sinks is not None else None
        if sk is not None:
            require(len(sk) == nq, "A3_LEN", f"attn_sinks len {len(sk)} != {nq}")
        rb = _to_f32_array(rel_pos_bias) if rel_pos_bias is not None else None
        if rb is not None:
            require(len(rb) == nq * slen, "A3_LEN", f"rel_pos_bias len {len(rb)} != {nq * slen}")
        oa = array("f", [0.0]) * (nq * hdim)
        p_kq, _k1 = _buf_ptr_u8(k_q)
        p_ksc, _k2 = _buf_ptr_u8(k_sc)
        if v_q is not None and v_sc is not None:
            p_vq, _k3 = _buf_ptr_u8(v_q)
            p_vsc, _k4 = _buf_ptr_u8(v_sc)
        else:
            p_vq, _k3 = ctypes.c_void_p(0), None
            p_vsc, _k4 = ctypes.c_void_p(0), None
        null_fp = ctypes.POINTER(ctypes.c_float)()
        sc_val = (1.0 / _math.sqrt(float(hdim))) if attn_scale is None else float(attn_scale)
        rc = self._lib.sv_nvfp4_gqa_v5_decode_cpu(
            _buf_ptr_f32(qa), p_kq, p_ksc, p_vq, p_vsc,
            _buf_ptr_f32(kb) if kb is not None else null_fp,
            _buf_ptr_f32(sk) if sk is not None else null_fp,
            _buf_ptr_f32(rb) if rb is not None else null_fp,
            _buf_ptr_f32(oa),
            nq, nkv, hdim, spos, slen, rcap,
            1 if k_eq_v else 0, sc_val, float(logit_softcap),
        )
        require(rc == SV_OK, f"GQA_V5_CPU_ERR_{rc}", f"sv_nvfp4_gqa_v5_decode_cpu failed rc={rc}")
        return oa

    def cuda_nvfp4_gqa_v5_decode_devptr(
        self,
        q_dp: int, k_q_dp: int, k_sc_dp: int, v_q_dp: int, v_sc_dp: int,
        k_bias_dp: int, attn_sinks_dp: int, rel_pos_bias_dp: int, out_dp: int,
        n_q_heads: int, n_kv_heads: int, hd: int,
        start_pos: int, seq_len: int, kv_ring_cap: int = 0,
        k_eq_v: bool = False, attn_scale: float = 0.0, logit_softcap: float = 0.0, stream_ptr: int = 0,
    ) -> None:
        import math as _math
        nq = require_exact_int(n_q_heads, "A3_BAD_INT", "n_q_heads")
        nkv = require_exact_int(n_kv_heads, "A3_BAD_INT", "n_kv_heads")
        hdim = require_exact_int(hd, "A3_BAD_INT", "hd")
        spos = require_exact_int(start_pos, "A3_BAD_INT", "start_pos")
        slen = require_exact_int(seq_len, "A3_BAD_INT", "seq_len")
        rcap = require_exact_int(kv_ring_cap, "A3_BAD_INT", "kv_ring_cap")
        require(nq > 0 and nkv > 0 and (nq % nkv) == 0, "A3_DIM", "invalid GQA head counts")
        require(hdim > 0 and (hdim % 16) == 0 and hdim <= 1024, "A3_DIM", f"invalid hd={hdim}")
        require(spos >= 0 and slen > 0 and rcap >= 0, "A3_DIM", "start_pos/kv_ring_cap must be >= 0 and seq_len > 0")
        require(not (rcap > 0 and slen > rcap), "A3_RING_OVERFLOW", f"seq_len={slen} > kv_ring_cap={rcap}")
        sc_val = (1.0 / _math.sqrt(float(hdim))) if attn_scale == 0.0 else float(attn_scale)
        rc = self._lib.sv_cuda_nvfp4_gqa_v5_decode_devptr(
            q_dp, k_q_dp, k_sc_dp, v_q_dp, v_sc_dp,
            k_bias_dp, attn_sinks_dp, rel_pos_bias_dp, out_dp,
            nq, nkv, hdim, spos, slen, rcap,
            1 if k_eq_v else 0, sc_val, float(logit_softcap), stream_ptr,
        )
        require(rc == SV_OK, f"GQA_V5_CUDA_ERR_{rc}", f"sv_cuda_nvfp4_gqa_v5_decode_devptr failed rc={rc}")

    def d4_4d4star_pack_cpu(self, x: Sequence[float] | array, n_groups128: int) -> bytes:
        xa = _to_f32_array(x)
        require(len(xa) == n_groups128 * 128, "D4STAR_PACK_LEN", "input len mismatch")
        out = bytearray(n_groups128 * 25)
        o_ptr, _ko = _buf_ptr_u8(out)
        rc = self._lib.sv_d4_4d4star_pack_cpu(_buf_ptr_f32(xa), o_ptr, n_groups128)
        require(rc == SV_OK, f"D4STAR_PACK_ERR_{rc}", f"sv_d4_4d4star_pack_cpu failed rc={rc}")
        return bytes(out)

    def dequant_d4_4d4star_h64_rows_cpu(self, src: bytes | bytearray, n_rows: int, cols: int) -> array:
        require(n_rows > 0 and cols > 0 and (cols % 128) == 0, "D4STAR_DIM", "invalid dims")
        require(len(src) == n_rows * (cols // 128) * 25, "W_LEN", "src byte length mismatch")
        dst = array("f", [0.0]) * (n_rows * cols)
        p_src, _ks = _buf_ptr_u8(src)
        rc = self._lib.sv_dequant_d4_4d4star_h64_rows_cpu(p_src, _buf_ptr_f32(dst), n_rows, cols)
        require(rc == SV_OK, f"D4STAR_DEQ_ERR_{rc}", f"sv_dequant_d4_4d4star_h64_rows_cpu failed rc={rc}")
        return dst

    def gemv_d4_4d4star_h64_cpu(
        self, w_packed: bytes | bytearray | ctypes.c_void_p, x: Sequence[float] | array, M: int, K: int
    ) -> array:
        xa = _to_f32_array(x)
        require(len(xa) == K, "X_LEN", f"len(x)={len(xa)} != K={K}")
        ya = array("f", [0.0]) * M
        if isinstance(w_packed, ctypes.c_void_p):
            w_ptr, _keep = w_packed, None
        else:
            if M > 0 and K > 0 and (K % 128) == 0:
                exp_b = M * (K // 128) * 25
                require(len(w_packed) == exp_b, "W_LEN", f"len(w_packed)={len(w_packed)} != expected {exp_b}")
            w_ptr, _keep = _buf_ptr_u8(w_packed)
        rc = self._lib.sv_gemv_d4_4d4star_h64_cpu(w_ptr, _buf_ptr_f32(xa), _buf_ptr_f32(ya), M, K)
        require(rc == SV_OK, f"D4STAR_CPU_ERR_{rc}", f"sv_gemv_d4_4d4star_h64_cpu failed rc={rc}")
        return ya

    def d4_shift256_h128_pack_cpu(self, x: Sequence[float] | array, n_groups128: int) -> bytes:
        xa = _to_f32_array(x)
        require(len(xa) == n_groups128 * 128, "D4H128_PACK_LEN", "input len mismatch")
        out = bytearray(n_groups128 * 33)
        o_ptr, _ko = _buf_ptr_u8(out)
        rc = self._lib.sv_d4_shift256_h128_pack_cpu(_buf_ptr_f32(xa), o_ptr, n_groups128)
        require(rc == SV_OK, f"D4H128_PACK_ERR_{rc}", f"sv_d4_shift256_h128_pack_cpu failed rc={rc}")
        return bytes(out)

    def gemv_d4_shift256_h128_cpu(
        self, w_packed: bytes | bytearray | ctypes.c_void_p, x: Sequence[float] | array, M: int, K: int
    ) -> array:
        xa = _to_f32_array(x)
        require(len(xa) == K, "X_LEN", f"len(x)={len(xa)} != K={K}")
        ya = array("f", [0.0]) * M
        if isinstance(w_packed, ctypes.c_void_p):
            w_ptr, _keep = w_packed, None
        else:
            if M > 0 and K > 0 and (K % 128) == 0:
                exp_b = M * (K // 128) * 33
                require(len(w_packed) == exp_b, "W_LEN", f"len(w_packed)={len(w_packed)} != expected {exp_b}")
            w_ptr, _keep = _buf_ptr_u8(w_packed)
        rc = self._lib.sv_gemv_d4_shift256_h128_cpu(w_ptr, _buf_ptr_f32(xa), _buf_ptr_f32(ya), M, K)
        require(rc == SV_OK, f"D4H128_CPU_ERR_{rc}", f"sv_gemv_d4_shift256_h128_cpu failed rc={rc}")
        return ya

    def cuda_linear_d4_4d4star_h64_devptr(
        self, w_dp: int, x_dp: int, x_rot_dp: int, y_dp: int, B: int, M: int, K: int, stream_ptr: int = 0
    ) -> None:
        rc = self._lib.sv_cuda_linear_d4_4d4star_h64_devptr(w_dp, x_dp, x_rot_dp, y_dp, B, M, K, stream_ptr)
        require(rc == SV_OK, f"D4STAR_LIN_CUDA_ERR_{rc}", f"sv_cuda_linear_d4_4d4star_h64_devptr failed rc={rc}")

    def cuda_linear_d4_shift256_h128_devptr(
        self, w_dp: int, x_dp: int, x_rot_dp: int, y_dp: int, B: int, M: int, K: int, stream_ptr: int = 0
    ) -> None:
        rc = self._lib.sv_cuda_linear_d4_shift256_h128_devptr(w_dp, x_dp, x_rot_dp, y_dp, B, M, K, stream_ptr)
        require(rc == SV_OK, f"D4H128_LIN_CUDA_ERR_{rc}", f"sv_cuda_linear_d4_shift256_h128_devptr failed rc={rc}")
