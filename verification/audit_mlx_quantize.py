#!/usr/bin/env python3
"""Probe the installed MLX affine format without reading model weights."""

from __future__ import annotations

import importlib.metadata
import json
from fractions import Fraction

import mlx.core as mx


SEED = 20261220
GROUP_SIZE = 64
BITS = 8
SHAPE = (130, 256)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def dtype_name(dtype: object) -> str:
    return str(dtype).rsplit(".", 1)[-1]


def finite(array: mx.array) -> bool:
    return bool(mx.all(mx.isfinite(array)).item())


def probe(dtype: mx.Dtype) -> dict[str, object]:
    mx.random.seed(SEED)
    weight = mx.random.normal(SHAPE).astype(dtype)
    quantized, scales, biases = mx.quantize(
        weight,
        group_size=GROUP_SIZE,
        bits=BITS,
        mode="affine",
    )
    dequantized = mx.dequantize(
        quantized,
        scales,
        biases,
        group_size=GROUP_SIZE,
        bits=BITS,
        mode="affine",
    )
    mx.eval(quantized, scales, biases, dequantized)

    require(weight.shape == SHAPE, "input shape changed")
    require(quantized.dtype == mx.uint32, "packed codes are not uint32")
    require(quantized.shape == (130, 64), "unexpected packed code shape")
    require(scales.shape == (130, 4), "unexpected scales shape")
    require(biases.shape == (130, 4), "unexpected biases shape")
    require(scales.dtype == dtype, "scale dtype differs from input dtype")
    require(biases.dtype == dtype, "bias dtype differs from input dtype")
    require(finite(scales), "non-finite scale")
    require(finite(biases), "non-finite bias")
    require(dequantized.shape == SHAPE, "dequantized shape differs from input")
    require(finite(dequantized), "non-finite dequantized value")

    return {
        "input_dtype": dtype_name(dtype),
        "packed_shape": list(quantized.shape),
        "packed_dtype": dtype_name(quantized.dtype),
        "scales_shape": list(scales.shape),
        "scales_dtype": dtype_name(scales.dtype),
        "biases_shape": list(biases.shape),
        "biases_dtype": dtype_name(biases.dtype),
        "dequantized_finite": True,
    }


def expect_type_error(call: object, label: str) -> None:
    try:
        call()  # type: ignore[operator]
    except TypeError:
        return
    raise RuntimeError(f"{label} was not rejected")


def main() -> None:
    bf16 = probe(mx.bfloat16)
    fp32 = probe(mx.float32)
    bf16_overhead = Fraction(2 * 16, GROUP_SIZE)
    fp32_overhead = Fraction(2 * 32, GROUP_SIZE)
    require(bf16_overhead == Fraction(1, 2), "BF16 overhead changed")
    require(fp32_overhead == Fraction(1, 1), "FP32 overhead changed")
    require(bf16["scales_dtype"] == "bfloat16", "BF16 scale control failed")
    require(fp32["scales_dtype"] == "float32", "FP32 scale control failed")

    try:
        mx.quantize(
            mx.random.normal((256, 130)),
            group_size=GROUP_SIZE,
            bits=BITS,
            mode="affine",
        )
    except ValueError:
        invalid_last_dimension_rejected = True
    else:
        raise RuntimeError("invalid last dimension was not rejected")

    mx.random.seed(SEED)
    weight = mx.random.normal(SHAPE).astype(mx.bfloat16)
    expect_type_error(
        lambda: mx.quantize(
            weight,
            group_size=GROUP_SIZE,
            bits=BITS,
            mode="affine",
            axis=-1,
        ),
        "axis keyword",
    )

    result = {
        "artifact_overhead_status": "NOT_MEASURED",
        "axis_keyword_rejected": True,
        "bf16_affine_overhead_bpw_exact": str(bf16_overhead),
        "bf16_probe": bf16,
        "bits": BITS,
        "fp32_affine_overhead_bpw_exact": str(fp32_overhead),
        "fp32_probe": fp32,
        "group_size": GROUP_SIZE,
        "guard_mutation_coverage": "NOT_SHOWN",
        "invalid_last_dimension_rejected": invalid_last_dimension_rejected,
        "mlx_version": importlib.metadata.version("mlx"),
        "scope": "SYNTHETIC_FORMAT_PROBE_ONLY_NOT_MODEL_VERIFICATION",
        "seed": SEED,
        "status": "PASS",
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
