#!/usr/bin/env python3
"""Audit pinned safetensors headers with independent standard-library code."""

from __future__ import annotations

from pathlib import Path
import hashlib
import json
import math
import re
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
HEADER_ROOT = ROOT / "verification" / "safetensors_headers"
DTYPE_SIZE = {"BF16": 2, "F16": 2, "F32": 4, "I8": 1, "U8": 1, "I64": 8, "U64": 8}

SOURCES = [
    {
        "name": "bf16",
        "repo": "meta-models/Muse-Glimmer-1.5-30B",
        "revision": "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
        "files": [f"model-{index:05d}-of-00012.safetensors" for index in range(1, 13)],
        "index": "model.safetensors.index.json",
        "local_index": ROOT / "models" / "bf16" / "model.safetensors.index.json",
    },
    {
        "name": "assistant_bf16",
        "repo": "meta-models/Muse-Glimmer-1.5-30B-assistant",
        "revision": "f8417c127ef82fd30337acd210ea2a89c9f9f65c",
        "files": ["model.safetensors"],
        "index": None,
        "local_index": None,
    },
    {
        "name": "int4",
        "repo": "meta-models/Muse-Glimmer-1.5-30B-INT4",
        "revision": "a40eef960bfbb0afd41ced4ba1fc168f46d968bf",
        "files": [f"model-{index:05d}-of-00004.safetensors" for index in range(1, 5)],
        "index": "model.safetensors.index.json",
        "local_index": ROOT / "models" / "int4" / "model.safetensors.index.json",
    },
    {
        "name": "assistant_int4",
        "repo": "meta-models/Muse-Glimmer-1.5-30B-INT4-assistant",
        "revision": "1966a87abdb368b106ae19d1382667ecf6d0b928",
        "files": ["model.safetensors"],
        "index": "model.safetensors.index.json",
        "local_index": ROOT / "models" / "assistant-int4" / "model.safetensors.index.json",
    },
]


def require(condition: bool, code: str, message: str) -> None:
    if not condition:
        raise RuntimeError(f"{code}: {message}")


def strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        require(key not in result, "DUPLICATE_JSON_KEY", key)
        result[key] = value
    return result


def parse_json(data: bytes) -> object:
    return json.loads(data, object_pairs_hook=strict_object)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_range(url: str, start: int, end: int) -> bytes:
    result = subprocess.run(
        [
            "curl", "--fail", "--location", "--silent", "--show-error",
            "--max-time", "90", "--max-filesize", str(max(2048, end + 1)),
            "--range", f"{start}-{end}", url,
        ],
        check=False,
        capture_output=True,
    )
    require(result.returncode == 0, "RANGE_FETCH", result.stderr.decode("utf-8", errors="replace"))
    data = result.stdout
    require(len(data) == end - start + 1, "RANGE_LENGTH", f"{url} returned {len(data)} bytes")
    return data


def fetch_headers() -> None:
    fetch_records: list[dict[str, object]] = []
    for source in SOURCES:
        for filename in source["files"]:
            url = f"https://huggingface.co/{source['repo']}/resolve/{source['revision']}/{filename}"
            first = fetch_range(url, 0, 7)
            header_length = struct.unpack("<Q", first)[0]
            require(0 < header_length <= 16 * 1024 * 1024, "HEADER_LENGTH", f"{filename}: {header_length}")
            header = fetch_range(url, 8, 8 + header_length - 1)
            parsed = parse_json(header)
            require(isinstance(parsed, dict), "HEADER_TYPE", filename)
            destination = HEADER_ROOT / source["name"] / f"{filename}.header.json"
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(header)
            fetch_records.append({
                "source": source["name"],
                "repo": source["repo"],
                "revision": source["revision"],
                "file": filename,
                "header_length": header_length,
                "header_sha256": sha256(header),
                "path": destination.relative_to(ROOT).as_posix(),
            })
            print(f"fetched {source['name']} {filename} header={header_length}")
    destination = HEADER_ROOT / "fetch_manifest.json"
    destination.write_text(json.dumps(fetch_records, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_fetch_records() -> list[dict[str, object]]:
    records = parse_json((HEADER_ROOT / "fetch_manifest.json").read_bytes())
    require(isinstance(records, list), "FETCH_MANIFEST", "Expected a list")
    return records


def product(shape: list[int]) -> int:
    return math.prod(shape)


def audit_source(source: dict[str, object], records: list[dict[str, object]]) -> dict[str, object]:
    name = source["name"]
    own = [record for record in records if record["source"] == name]
    require(len(own) == len(source["files"]), "SHARD_COUNT", name)
    tensors: dict[str, dict[str, object]] = {}
    total_data_bytes = 0
    total_file_bytes = 0
    for record in own:
        header_path = ROOT / record["path"]
        raw = header_path.read_bytes()
        require(len(raw) == record["header_length"], "LOCAL_HEADER_LENGTH", str(header_path))
        require(sha256(raw) == record["header_sha256"], "LOCAL_HEADER_SHA256", str(header_path))
        header = parse_json(raw)
        data_end = 0
        for tensor_name, info in header.items():
            if tensor_name == "__metadata__":
                continue
            require(tensor_name not in tensors, "DUPLICATE_TENSOR", tensor_name)
            require(info["dtype"] in DTYPE_SIZE, "DTYPE", f"{tensor_name}: {info['dtype']}")
            shape = info["shape"]
            start, end = info["data_offsets"]
            expected_bytes = product(shape) * DTYPE_SIZE[info["dtype"]]
            require(end - start == expected_bytes, "TENSOR_BYTES", tensor_name)
            tensors[tensor_name] = info
            data_end = max(data_end, end)
        total_data_bytes += data_end
        total_file_bytes += 8 + len(raw) + data_end

    if source["local_index"] is not None:
        index = parse_json(Path(source["local_index"]).read_bytes())
        require(set(index["weight_map"]) == set(tensors), "INDEX_TENSOR_SET", name)
        require(index["metadata"]["total_size"] == total_data_bytes, "INDEX_TOTAL_SIZE", name)

    result: dict[str, object] = {
        "tensor_count": len(tensors),
        "data_bytes": total_data_bytes,
        "file_bytes_including_headers": total_file_bytes,
        "shards": len(own),
    }
    if name in ("bf16", "assistant_bf16"):
        require(all(info["dtype"] == "BF16" for info in tensors.values()), "BF16_DTYPE", name)
        result["logical_parameters"] = sum(product(info["shape"]) for info in tensors.values())
        result["logical_bytes"] = result["logical_parameters"] * 2
        require(result["logical_bytes"] == total_data_bytes, "BF16_LOGICAL_BYTES", name)
    else:
        groups: dict[str, set[int]] = {"language_model": set(), "vision_encoder": set(), "assistant": set()}
        packed_count = 0
        for tensor_name, info in tensors.items():
            if not tensor_name.endswith(".weight_packed"):
                continue
            packed_count += 1
            scale_name = tensor_name[:-len(".weight_packed")] + ".weight_scale"
            require(scale_name in tensors, "MISSING_SCALE", scale_name)
            packed_shape = info["shape"]
            scale_shape = tensors[scale_name]["shape"]
            require(len(packed_shape) == 2 and len(scale_shape) == 2, "PACKED_RANK", tensor_name)
            require(packed_shape[0] == scale_shape[0], "PACKED_ROWS", tensor_name)
            logical_columns = packed_shape[1] * 2
            require(logical_columns % scale_shape[1] == 0, "GROUP_DIVISIBILITY", tensor_name)
            group = logical_columns // scale_shape[1]
            scope = "language_model" if ".language_model." in tensor_name or tensor_name.startswith("lm_head.") else "vision_encoder" if ".vision_tower." in tensor_name else "assistant"
            groups[scope].add(group)
            for suffix in (".weight_offset", ".weight_min"):
                alternate = tensor_name[:-len(".weight_packed")] + suffix
                if alternate in tensors:
                    require(tensors[alternate]["shape"] == scale_shape, "PACKED_AUX_SHAPE", alternate)
        result["packed_matrix_count"] = packed_count
        result["group_sizes"] = {key: sorted(value) for key, value in groups.items() if value}
    return result


def classify_bf16(tensors: dict[str, dict[str, object]]) -> dict[str, object]:
    categories = {
        "lm_dense_mlps": [0, 0],
        "lm_attention_q_gate_o": [0, 0],
        "lm_attention_k_v": [0, 0],
        "lm_embed_and_head": [0, 0],
        "lm_norms": [0, 0],
        "vision_total": [0, 0],
    }
    layer_bytes: dict[int, int] = {}
    input_dimensions: list[int] = []
    non_vocab_output_dimensions: list[int] = []
    vocab_dimensions: list[int] = []
    vision_linear_count = 0
    lm_linear_count = 0
    adapter_projection_count = 0
    for name, info in tensors.items():
        count = product(info["shape"])
        size = count * 2
        category = None
        layer_match = re.match(r"model\.language_model\.layers\.(\d+)\.", name)
        if layer_match:
            layer = int(layer_match.group(1))
            layer_bytes[layer] = layer_bytes.get(layer, 0) + size
            if ".mlp." in name and name.endswith(".weight"):
                category = "lm_dense_mlps"
            elif ".self_attn." in name and any(part in name for part in ("q_proj", "gate_proj", "o_proj")):
                category = "lm_attention_q_gate_o"
            elif ".self_attn." in name and any(part in name for part in ("k_proj", "v_proj")):
                category = "lm_attention_k_v"
            elif "layernorm" in name or name.endswith(".norm.weight"):
                category = "lm_norms"
        elif name in ("lm_head.weight", "model.language_model.embed_tokens.weight"):
            category = "lm_embed_and_head"
        elif name == "model.language_model.norm.weight":
            category = "lm_norms"
        elif name.startswith("model.vision_") or name.startswith("vision_"):
            category = "vision_total"
        require(category is not None, "UNCLASSIFIED_TENSOR", name)
        categories[category][0] += 1
        categories[category][1] += count

        if name.endswith(".weight") and len(info["shape"]) == 2:
            is_vision_linear = ".vision_tower.layers." in name and any(part in name for part in ("q_proj", "k_proj", "v_proj", "proj", "fc1", "fc2"))
            is_lm_linear = ("_proj" in name and ".language_model." in name) or name in ("lm_head.weight", "model.language_model.embed_tokens.weight")
            is_adapter_projection = name in ("model.vision_adapter.fc1.weight", "model.vision_adapter.fc2.weight", "model.vision_projection.weight")
            if is_vision_linear or is_lm_linear or is_adapter_projection:
                input_dimensions.append(info["shape"][1])
                if name in ("lm_head.weight", "model.language_model.embed_tokens.weight"):
                    vocab_dimensions.append(info["shape"][0])
                else:
                    non_vocab_output_dimensions.append(info["shape"][0])
            if is_vision_linear:
                vision_linear_count += 1
            if is_lm_linear:
                lm_linear_count += 1
            if is_adapter_projection:
                adapter_projection_count += 1

    expected = {
        "lm_dense_mlps": [156, 20733493248],
        "lm_attention_q_gate_o": [156, 4253024256],
        "lm_attention_k_v": [104, 177209344],
        "lm_embed_and_head": [2, 2689662976],
        "lm_norms": [209, 1391104],
        "vision_total": [809, 1921845760],
    }
    require(categories == expected, "CATEGORY_CENSUS", json.dumps(categories, sort_keys=True))
    require(len(tensors) == 1436, "TENSOR_COUNT", str(len(tensors)))
    require(sum(value[1] for value in categories.values()) == 29776626688, "GRAND_TOTAL", "Parameter mismatch")
    require(len(layer_bytes) == 52 and len(set(layer_bytes.values())) == 1, "LAYER_BYTES", "Layer sizes differ")
    require(vision_linear_count == 300, "VISION_LINEAR_COUNT", str(vision_linear_count))
    require(lm_linear_count == 418, "LM_LINEAR_COUNT", str(lm_linear_count))
    require(adapter_projection_count == 3, "ADAPTER_PROJECTION_COUNT", str(adapter_projection_count))
    require(lm_linear_count + vision_linear_count + adapter_projection_count == 721, "TOTAL_LINEAR_COUNT", "Expected 721")
    def gcd_all(dimensions: list[int]) -> int:
        result = dimensions[0]
        for dimension in dimensions[1:]:
            result = math.gcd(result, dimension)
        return result

    input_gcd = gcd_all(input_dimensions)
    non_vocab_output_gcd = gcd_all(non_vocab_output_dimensions)
    vocab_gcd = gcd_all(vocab_dimensions + [256])
    require(input_gcd == 256, "INPUT_DIMENSION_GCD", str(input_gcd))
    require(non_vocab_output_gcd == 256, "NON_VOCAB_OUTPUT_GCD", str(non_vocab_output_gcd))
    require(vocab_dimensions == [202048, 202048], "VOCAB_SHAPES", str(vocab_dimensions))
    require(vocab_gcd == 64, "VOCAB_GCD", str(vocab_gcd))
    require(202048 % 256 == 64 and 6656 % 256 == 0, "VOCAB_WITNESS", "Exact vocabulary witness failed")
    return {
        "categories": {key: {"tensors": value[0], "parameters": value[1]} for key, value in categories.items()},
        "grand_total_parameters": sum(value[1] for value in categories.values()),
        "one_layer_bf16_bytes": next(iter(layer_bytes.values())),
        "one_layer_bf16_mib": next(iter(layer_bytes.values())) / (1024 * 1024),
        "quantization_input_dimension_gcd": input_gcd,
        "non_vocab_output_dimension_gcd": non_vocab_output_gcd,
        "vocab_dimension_gcd_with_256": vocab_gcd,
        "vocab_dimensions": vocab_dimensions,
        "lm_linear_count": lm_linear_count,
        "vision_linear_count": vision_linear_count,
        "adapter_projection_count": adapter_projection_count,
    }


def load_all_tensors(records: list[dict[str, object]], source_name: str) -> dict[str, dict[str, object]]:
    tensors: dict[str, dict[str, object]] = {}
    for record in records:
        if record["source"] != source_name:
            continue
        header = parse_json((ROOT / record["path"]).read_bytes())
        for name, info in header.items():
            if name != "__metadata__":
                tensors[name] = info
    return tensors


def verify() -> dict[str, object]:
    records = load_fetch_records()
    sources = {source["name"]: source for source in SOURCES}
    audits = {name: audit_source(source, records) for name, source in sources.items()}
    require(audits["bf16"]["tensor_count"] == 1436, "BF16_COUNT", "Expected 1436")
    require(audits["bf16"]["logical_parameters"] == 29776626688, "BF16_PARAMS", "Expected 29776626688")
    require(audits["assistant_bf16"]["logical_parameters"] == 2772159744, "ASSISTANT_PARAMS", "Expected 2772159744")
    census = classify_bf16(load_all_tensors(records, "bf16"))
    require(audits["int4"]["group_sizes"].get("language_model") == [256], "INT4_LM_GROUP", str(audits["int4"]["group_sizes"]))
    require(audits["int4"]["group_sizes"].get("vision_encoder") == [32], "INT4_VISION_GROUP", str(audits["int4"]["group_sizes"]))
    require(audits["assistant_int4"]["group_sizes"].get("assistant") == [256], "INT4_ASSISTANT_GROUP", str(audits["assistant_int4"]["group_sizes"]))
    return {
        "status": "PASS",
        "source_audits": audits,
        "bf16_independent_census": census,
    }


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--fetch":
        fetch_headers()
        return
    try:
        report = verify()
    except Exception as error:
        sys.stderr.write(f"FAIL: {error}\n")
        raise SystemExit(1) from error
    encoded = json.dumps(report, indent=2, sort_keys=True)
    print(encoded)
    print(f"PAYLOAD_SHA256={sha256(encoded.encode('utf-8'))}")


if __name__ == "__main__":
    main()
