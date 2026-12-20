#!/usr/bin/env python3
"""Pack one real Muse Glimmer decoder layer without loading the full model."""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
from pathlib import Path

import mlx.core as mx
import torch
from safetensors import safe_open


ROOT = Path(__file__).resolve().parents[1]
GROUP_SIZE = 64
PILOT_BITS = 8
MAX_PEAK_RSS_BYTES = 8 * 1024**3
NESTED_VISION_PREFIXES = (
    "model.vision_tower.",
    "model.vision_adapter.",
    "model.vision_projection.",
    "model.perception_emb_norm.",
)
EXPECTED_SHAPES = {
    "input_layernorm.weight": (6656,),
    "post_attention_layernorm.weight": (6656,),
    "pre_feedforward_layernorm.weight": (6656,),
    "post_feedforward_layernorm.weight": (6656,),
    "self_attn.q_proj.weight": (4096, 6656),
    "self_attn.k_proj.weight": (256, 6656),
    "self_attn.v_proj.weight": (256, 6656),
    "self_attn.gate_proj.weight": (4096, 6656),
    "self_attn.o_proj.weight": (6656, 4096),
    "mlp.gate_proj.weight": (19968, 6656),
    "mlp.up_proj.weight": (19968, 6656),
    "mlp.down_proj.weight": (6656, 19968),
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object, *, exclusive: bool = False) -> None:
    mode = "x" if exclusive else "w"
    with path.open(mode, encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def sanitize_key(key: str) -> str:
    if "rotary_emb.inv_freq" in key:
        raise RuntimeError(f"unexpected rotary tensor: {key}")
    if key.startswith("model.language_model."):
        return key.replace("model.language_model.", "language_model.model.", 1)
    if key.startswith(NESTED_VISION_PREFIXES):
        return key[len("model.") :]
    if key.startswith(("model.", "lm_head.")):
        return "language_model." + key
    return key


def torch_bf16_to_mlx(tensor: torch.Tensor) -> mx.array:
    require(tensor.dtype == torch.bfloat16, f"expected BF16, got {tensor.dtype}")
    require(tensor.is_contiguous(), "source tensor is not contiguous")
    bits = mx.array(tensor.view(torch.uint16).numpy())
    return bits.view(mx.bfloat16)


def pilot_bits(relative_key: str) -> int | None:
    if relative_key.endswith("layernorm.weight"):
        return None
    if relative_key.endswith(("self_attn.k_proj.weight", "self_attn.v_proj.weight")):
        return None
    return PILOT_BITS


def locate_layer(source: Path, layer: int) -> tuple[dict[str, Path], dict[str, tuple[int, ...]]]:
    prefix = f"model.language_model.layers.{layer}."
    locations: dict[str, Path] = {}
    shapes: dict[str, tuple[int, ...]] = {}
    for shard in sorted(source.glob("model-*.safetensors")):
        with safe_open(shard, framework="pt") as handle:
            for key in handle.keys():
                if not key.startswith(prefix):
                    continue
                require(key not in locations, f"duplicate source tensor: {key}")
                locations[key] = shard
                shapes[key] = tuple(handle.get_slice(key).get_shape())
    expected = {prefix + name for name in EXPECTED_SHAPES}
    require(set(locations) == expected, "layer tensor set differs from the audited census")
    for key, shape in shapes.items():
        relative = key[len(prefix) :]
        require(shape == EXPECTED_SHAPES[relative], f"shape mismatch for {key}: {shape}")
    return locations, shapes


def pack_layer(source: Path, output: Path, layer: int) -> tuple[dict, dict[str, object]]:
    locations, shapes = locate_layer(source, layer)
    prefix = f"model.language_model.layers.{layer}."
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    quantization: dict[str, object] = {
        "group_size": GROUP_SIZE,
        "bits": PILOT_BITS,
        "mode": "affine",
    }
    packed: dict[str, mx.array] = {}
    records: list[dict[str, object]] = []

    for shard in sorted(set(locations.values())):
        with safe_open(shard, framework="pt") as handle:
            keys = sorted(key for key in locations if locations[key] == shard)
            for key in keys:
                relative = key[len(prefix) :]
                bits = pilot_bits(relative)
                tensor = handle.get_tensor(key)
                require(tuple(tensor.shape) == shapes[key], f"loaded shape changed: {key}")
                weight = torch_bf16_to_mlx(tensor)
                del tensor
                target = sanitize_key(key)
                source_bytes = weight.size * 2
                if bits is None:
                    packed[target] = weight
                    output_bytes = weight.nbytes
                    if relative.endswith("proj.weight"):
                        quantization[target[: -len(".weight")]] = False
                    record = {
                        "source_key": key,
                        "target_key": target,
                        "bits": "BF16",
                        "source_bytes": source_bytes,
                        "output_bytes": output_bytes,
                    }
                else:
                    require(weight.ndim == 2, f"quantized pilot tensor is not a matrix: {key}")
                    require(weight.shape[-1] % GROUP_SIZE == 0, f"input axis does not tile: {key}")
                    quantized, scales, biases = mx.quantize(
                        weight,
                        group_size=GROUP_SIZE,
                        bits=bits,
                        mode="affine",
                    )
                    mx.eval(quantized, scales, biases)
                    require(quantized.dtype == mx.uint32, f"packed dtype mismatch: {key}")
                    require(scales.dtype == mx.bfloat16, f"scale dtype mismatch: {key}")
                    require(biases.dtype == mx.bfloat16, f"bias dtype mismatch: {key}")
                    module_path = target[: -len(".weight")]
                    packed[module_path + ".weight"] = quantized
                    packed[module_path + ".scales"] = scales
                    packed[module_path + ".biases"] = biases
                    params = {"group_size": GROUP_SIZE, "bits": bits, "mode": "affine"}
                    quantization[module_path] = params
                    output_bytes = quantized.nbytes + scales.nbytes + biases.nbytes
                    record = {
                        "source_key": key,
                        "target_key": target,
                        "module_path": module_path,
                        "bits": bits,
                        "group_size": GROUP_SIZE,
                        "axis": -1,
                        "source_bytes": source_bytes,
                        "output_bytes": output_bytes,
                        "packed_shape": list(quantized.shape),
                        "scales_shape": list(scales.shape),
                        "biases_shape": list(biases.shape),
                    }
                    del quantized, scales, biases, weight
                records.append(record)

    config["quantization"] = quantization
    config["quantization_config"] = dict(quantization)
    output.mkdir(parents=True, exist_ok=False)
    model_path = output / "model.safetensors"
    mx.save_safetensors(str(model_path), packed, metadata={"format": "mlx"})
    total_size = sum(array.nbytes for array in packed.values())
    index = {
        "metadata": {"total_size": total_size},
        "weight_map": {key: model_path.name for key in sorted(packed)},
    }
    write_json(output / "model.safetensors.index.json", index)
    write_json(output / "config.json", config)
    packed.clear()

    sum_files = ["config.json", "model.safetensors", "model.safetensors.index.json"]
    sums = "".join(f"{sha256(output / name)}  {name}\n" for name in sum_files)
    (output / "SHA256SUMS").write_text(sums, encoding="utf-8", newline="\n")
    return config, {"records": records, "output_bytes": total_size, "output_tensors": len(index["weight_map"])}


def verify_pilot(source: Path, output: Path, layer: int, config: dict, records: list[dict]) -> list[dict]:
    loaded = mx.load(str(output / "model.safetensors"))
    locations, _ = locate_layer(source, layer)
    prefix = f"model.language_model.layers.{layer}."
    expected_keys = set()
    for record in records:
        target = str(record["target_key"])
        if record["bits"] == "BF16":
            expected_keys.add(target)
        else:
            module_path = str(record["module_path"])
            expected_keys.update({module_path + ".weight", module_path + ".scales", module_path + ".biases"})
    require(set(loaded) == expected_keys, "packed tensor set mismatch")

    checks: list[dict] = []
    for shard in sorted(set(locations.values())):
        with safe_open(shard, framework="pt") as handle:
            for key in sorted(k for k in locations if locations[k] == shard):
                relative = key[len(prefix) :]
                bits = pilot_bits(relative)
                source_weight = torch_bf16_to_mlx(handle.get_tensor(key))
                target = sanitize_key(key)
                if bits is None:
                    target_weight = loaded[target]
                    exact = bool(mx.all(source_weight == target_weight).item())
                    require(exact, f"BF16 copy differs: {key}")
                    checks.append({"source_key": key, "bits": "BF16", "exact": True})
                    del target_weight
                else:
                    module_path = target[: -len(".weight")]
                    quantized = loaded[module_path + ".weight"]
                    scales = loaded[module_path + ".scales"]
                    biases = loaded[module_path + ".biases"]
                    require(scales.dtype == mx.bfloat16, f"saved scale dtype changed: {key}")
                    require(biases.dtype == mx.bfloat16, f"saved bias dtype changed: {key}")
                    restored = mx.dequantize(
                        quantized,
                        scales,
                        biases,
                        group_size=GROUP_SIZE,
                        bits=bits,
                        mode="affine",
                    )
                    mx.eval(restored)
                    require(restored.shape == source_weight.shape, f"restored shape mismatch: {key}")
                    require(bool(mx.all(mx.isfinite(restored)).item()), f"non-finite restored weight: {key}")
                    difference = (restored.astype(mx.float32) - source_weight.astype(mx.float32)).abs()
                    max_abs_error = float(mx.max(difference).item())
                    mean_abs_error = float(mx.mean(difference).item())
                    checks.append({
                        "source_key": key,
                        "bits": bits,
                        "max_abs_error": max_abs_error,
                        "mean_abs_error": mean_abs_error,
                        "finite": True,
                    })
                    del quantized, scales, biases, restored, difference
                del source_weight
    loaded.clear()

    for name in ("config.json", "model.safetensors", "model.safetensors.index.json"):
        expected_line = next(line for line in (output / "SHA256SUMS").read_text().splitlines() if line.endswith("  " + name))
        require(expected_line.split()[0] == sha256(output / name), f"SHA256SUMS mismatch: {name}")
    require(config["quantization"]["group_size"] == GROUP_SIZE, "config group size changed")
    return checks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=ROOT / "models" / "bf16")
    parser.add_argument("--output", type=Path, default=ROOT / "quant" / "tier1-layer0-pilot")
    parser.add_argument("--receipt", type=Path, default=ROOT / "receipts" / "tier1-layer0-pilot.json")
    parser.add_argument("--layer", type=int, default=0)
    args = parser.parse_args()
    require(args.layer == 0, "this pilot is pinned to the audited layer-0 shapes")
    require(not args.output.exists(), f"refusing to overwrite {args.output}")
    require(not args.receipt.exists(), f"refusing to overwrite {args.receipt}")

    config, build = pack_layer(args.source, args.output, args.layer)
    records = build["records"]
    require(isinstance(records, list), "invalid build records")
    checks = verify_pilot(args.source, args.output, args.layer, config, records)
    peak = peak_rss_bytes()
    require(peak <= MAX_PEAK_RSS_BYTES, f"peak RSS {peak} exceeds {MAX_PEAK_RSS_BYTES}")
    source_bytes = sum(int(record["source_bytes"]) for record in records)
    output_bytes = int(build["output_bytes"])
    source_parameters = source_bytes // 2
    receipt = {
        "axis": -1,
        "build_scope": "ONE_REAL_DECODER_LAYER_ONE_TENSOR_AT_A_TIME",
        "checks": checks,
        "group_size": GROUP_SIZE,
        "output_bytes": output_bytes,
        "output_sha256": sha256(args.output / "model.safetensors"),
        "output_tensors": build["output_tensors"],
        "peak_rss_bytes": peak,
        "peak_rss_limit_bytes": MAX_PEAK_RSS_BYTES,
        "peak_rss_scope": "PROCESS_RUSAGE_SELF_HIGH_WATER_MARK",
        "pilot_effective_bpw": output_bytes * 8 / source_parameters,
        "source_bytes": source_bytes,
        "source_parameters": source_parameters,
        "source_repository": "meta-models/Muse-Glimmer-1.5-30B",
        "source_revision": "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
        "status": "PASS_PILOT_FORMAT_ONLY_NOT_TIER1_ALLOCATION",
        "tensors": records,
    }
    write_json(args.receipt, receipt, exclusive=True)
    print(json.dumps({
        "output_bytes": output_bytes,
        "peak_rss_bytes": peak,
        "pilot_effective_bpw": receipt["pilot_effective_bpw"],
        "receipt": str(args.receipt),
        "status": receipt["status"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
