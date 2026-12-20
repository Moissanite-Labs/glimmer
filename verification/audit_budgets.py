#!/usr/bin/env python3
"""Recompute Muse Glimmer tier budgets from config with exact rational arithmetic."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024 ** 3


def require(condition: bool, code: str, message: str) -> None:
    if not condition:
        raise RuntimeError(f"{code}: {message}")


def mlx_bpw(bits: int, group_size: int = 64) -> Fraction:
    return Fraction(bits) + Fraction(32, group_size)


def rounded(value: Fraction, digits: int) -> float:
    return round(float(value), digits)


def main() -> None:
    config = json.loads((ROOT / "models" / "bf16" / "config.json").read_text(encoding="utf-8"))
    text = config["text_config"]
    vision = config["vision_config"]

    layers = text["num_hidden_layers"]
    hidden = text["hidden_size"]
    intermediate = text["intermediate_size"]
    query_dim = text["num_attention_heads"] * text["head_dim"]
    kv_dim = text["num_key_value_heads"] * text["head_dim"]
    vocab = text["vocab_size"]
    head_dim = text["head_dim"]
    global_layers = frozenset(index for index, kind in enumerate(text["layer_types"]) if kind == "full_attention")
    local_layers = frozenset(index for index, kind in enumerate(text["layer_types"]) if kind == "sliding_attention")
    require(len(global_layers) == 13 and len(local_layers) == 39, "ATTENTION_LAYERS", "Expected 13 global and 39 local")
    require(all(text["layer_rope_theta"][index] == 0 for index in global_layers), "GLOBAL_ROPE", "Global layer with RoPE")

    embed = vocab * hidden
    head = vocab * hidden
    qgo_per_layer = 3 * query_dim * hidden
    kv_per_layer = 2 * kv_dim * hidden
    mlp_per_layer = 3 * intermediate * hidden
    lm_qgo = layers * qgo_per_layer
    lm_kv = layers * kv_per_layer
    lm_mlp = layers * mlp_per_layer
    lm_norms = layers * 4 * hidden + hidden

    vision_layers = vision["num_hidden_layers"]
    vision_hidden = vision["hidden_size"]
    vision_intermediate = vision["intermediate_size"]
    vision_linear = vision_layers * (4 * vision_hidden * vision_hidden + 2 * vision_intermediate * vision_hidden)
    vision_small = vision_layers * (4 * vision_hidden + vision_intermediate + vision_hidden + 4 * vision_hidden)
    vision_pre_post = 4 * vision_hidden
    patch_columns = 3 * vision["patch_size"] * vision["patch_size"] * vision["patch_temporal"]
    vision_patch = vision_hidden * patch_columns + vision["max_position_embeddings"] * vision_hidden
    projector_hidden = config["projector_hidden_size"]
    out_hidden = config["out_hidden_size"]
    vision_adapter = projector_hidden * out_hidden + projector_hidden * projector_hidden
    vision_projection = hidden * projector_hidden
    vision_total = vision_linear + vision_small + vision_pre_post + vision_patch + vision_adapter + vision_projection
    grand_total = embed + head + lm_qgo + lm_kv + lm_mlp + lm_norms + vision_total
    require(grand_total == 29776626688, "GRAND_TOTAL", str(grand_total))
    require(vision_total == 1921845760, "VISION_TOTAL", str(vision_total))

    cliff_layers = frozenset({0, 1, 50, 51})
    stated_union = global_layers | cliff_layers
    require(len(stated_union) == 16, "CRITICAL_UNION", str(len(stated_union)))
    require(global_layers & cliff_layers == frozenset({51}), "OVERLAP", "Expected only layer 51 to overlap")
    dflash_layers = frozenset(json.loads((ROOT / "models" / "assistant-bf16" / "config.json").read_text(encoding="utf-8"))["dflash_config"]["target_layer_ids"])
    require(49 in dflash_layers and 49 not in stated_union, "DFLASH_49", "Layer 49 must be a DFlash-only addition")

    swa_bytes = len(local_layers) * text["sliding_window"] * 2 * text["num_key_value_heads"] * head_dim * 2
    global_scalars_per_token = len(global_layers) * 2 * text["num_key_value_heads"] * head_dim
    require(swa_bytes == 78 * 1024 * 1024, "SWA_BYTES", str(swa_bytes))
    require(global_scalars_per_token == 6656, "GLOBAL_SCALARS", str(global_scalars_per_token))

    def tier(critical_count: int, critical_layers: frozenset[int]) -> dict[str, object]:
        require(critical_count == len(critical_layers), "TIER_LAYER_COUNT", "Count and set differ")
        remaining = layers - critical_count
        lm_bits = (
            lm_norms * 16
            + lm_kv * 16
            + (embed + head) * mlx_bpw(8)
            + critical_count * qgo_per_layer * mlx_bpw(8)
            + remaining * qgo_per_layer * mlx_bpw(6)
            + critical_count * mlp_per_layer * mlx_bpw(6)
            + remaining * mlp_per_layer * mlx_bpw(5)
        )
        vision_bits = vision_linear * mlx_bpw(8) + (vision_total - vision_linear) * 16
        total_bits = lm_bits + vision_bits
        lm_bytes = lm_bits / 8
        vision_bytes = vision_bits / 8
        total_bytes = lm_bytes + vision_bytes
        kv_bytes = swa_bytes + Fraction(131072 * global_scalars_per_token, 8) * mlx_bpw(8)
        peak = total_bytes / GIB + Fraction(18, 10) + kv_bytes / GIB + 6
        speed = Fraction(400) / (lm_bytes / Fraction(10 ** 9)) * Fraction(80, 100)
        return {
            "critical_layer_count": critical_count,
            "critical_layers": sorted(critical_layers),
            "total_bits_exact": str(total_bits),
            "effective_bpw_exact": str(total_bits / grand_total),
            "effective_bpw": rounded(total_bits / grand_total, 6),
            "lm_weights_gib": rounded(lm_bytes / GIB, 6),
            "vision_weights_gib": rounded(vision_bytes / GIB, 6),
            "total_weights_gib": rounded(total_bytes / GIB, 6),
            "total_weights_gib_exact": str(total_bytes / GIB),
            "q8_kv_128k_gib": rounded(kv_bytes / GIB, 9),
            "q8_kv_128k_gib_exact": str(kv_bytes / GIB),
            "peak_128k_gib_with_assumptions": rounded(peak, 6),
            "projected_single_token_s_at_80pct": rounded(speed, 6),
            "projected_dflash_token_s_at_2_1x": rounded(speed * Fraction(21, 10), 6),
        }

    draft = tier(17, frozenset(range(17)))
    stated = tier(len(stated_union), stated_union)
    with_dflash_49 = tier(17, stated_union | frozenset({49}))

    require(draft["effective_bpw"] == 6.510018, "DRAFT_REPLICA_BPW", str(draft["effective_bpw"]))
    require(draft["total_weights_gib"] == 22.566687, "DRAFT_REPLICA_WEIGHTS", str(draft["total_weights_gib"]))
    require(stated["effective_bpw"] == 6.491134, "STATED_BPW", str(stated["effective_bpw"]))
    require(with_dflash_49["effective_bpw"] == draft["effective_bpw"], "DFLASH_49_BPW", "Seventeen unique layers should reproduce the draft rate")
    require(with_dflash_49["total_bits_exact"] == draft["total_bits_exact"], "DFLASH_49_BITS", "Bit total depends only on count")

    kv_table: dict[str, object] = {}
    for context in (4096, 32768, 131072, 262144, 524288, 1048576):
        row: dict[str, object] = {}
        for name, bits in (("bf16", Fraction(16)), ("q8_g64", mlx_bpw(8)), ("q4_1_g32", mlx_bpw(4, 32)), ("siliquant_3b3b", Fraction(49, 16))):
            total = swa_bytes + Fraction(context * global_scalars_per_token, 8) * bits
            row[name] = {"exact_gib": str(total / GIB), "rounded_gib": rounded(total / GIB, 4)}
        kv_table[str(context)] = row

    report = {
        "status": "PASS",
        "evidence_class": "exact for parameters, bits, bytes, and KV; projected for speed; drafter and 6 GiB reserve are assumptions",
        "grand_total_parameters": grand_total,
        "global_layers": sorted(global_layers),
        "cliff_layers": sorted(cliff_layers),
        "stated_union_count": len(stated_union),
        "double_counted_layer_in_draft": 51,
        "draft_17_layer_replica": draft,
        "stated_16_layer_union": stated,
        "alternative_17_unique_with_dflash_49": with_dflash_49,
        "stated_minus_draft": {
            "effective_bpw": rounded(Fraction(stated["effective_bpw_exact"]) - Fraction(draft["effective_bpw_exact"]), 9),
            "total_weights_gib": rounded(Fraction(stated["total_weights_gib_exact"]) - Fraction(draft["total_weights_gib_exact"]), 9),
        },
        "kv_table": kv_table,
        "draft_replica_note": "The 17-layer draft replica checks bit arithmetic only. Its layer set is invalid because layer 51 is counted twice.",
        "alternative_quality_note": "Adding layer 49 preserves the draft bit total but changes which layers receive more bits. Quality is unmeasured until the frozen evaluation runs.",
        "draft_rounding_note": "The draft script rounds KV GiB to four decimals before its peak-RAM sum. This audit keeps KV as Fraction throughout.",
    }
    encoded = json.dumps(report, indent=2, sort_keys=True)
    print(encoded)
    print(f"PAYLOAD_SHA256={hashlib.sha256(encoded.encode('utf-8')).hexdigest()}")


if __name__ == "__main__":
    main()
