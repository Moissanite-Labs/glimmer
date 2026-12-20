from pathlib import Path
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
import hashlib
import json
import sysconfig

ROOT = Path('<PROJECT_ROOT>')
PLAN = ROOT / 'prereg_exact_scaling_plan_v2.json'
PARENT_PATH = ROOT / 'prereg_muse_glimmer_15_m1max.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def record(relative):
    path = ROOT / relative
    return {'path': relative, 'bytes': path.stat().st_size, 'sha256': sha(path)}


def load(relative):
    return json.loads((ROOT / relative).read_text(encoding='utf-8'))


def main():
    require_not_exists = not PLAN.exists()
    if not require_not_exists:
        raise RuntimeError('refusing to overwrite existing plan')
    parent = load('prereg_muse_glimmer_15_m1max.json')
    calibrate = load('receipts/calibrate-layers0-3-text.json')
    purelib = Path(sysconfig.get_path('purelib')).resolve()
    mlx_vlm_version = importlib_metadata.version('mlx-vlm')
    dist_info = purelib / f'mlx_vlm-{mlx_vlm_version}.dist-info'
    direct_url = json.loads((dist_info / 'direct_url.json').read_text(encoding='utf-8'))
    mlx_vlm_commit = direct_url['vcs_info']['commit_id']
    require_commit = parent['upstream_commits']['mlx_vlm_pr_3022']
    if mlx_vlm_commit != require_commit or direct_url['vcs_info'].get('requested_revision') != require_commit:
        raise RuntimeError('installed mlx_vlm commit does not match the parent preregistration')

    def external_record(relative):
        path = purelib / relative
        return {'path': relative, 'bytes': path.stat().st_size, 'sha256': sha(path)}

    package_files = sorted(
        path for path in (purelib / 'mlx_vlm').rglob('*')
        if path.is_file() and '__pycache__' not in path.parts
    )
    runtime_files = [external_record(path.relative_to(purelib).as_posix()) for path in package_files]
    runtime_files += [external_record(f'{dist_info.name}/{name}')
                      for name in ('METADATA', 'direct_url.json', 'RECORD')]
    script_paths = [
        'scripts/prepare_exact_scaling_data.py',
        'verification/verify_exact_scaling_prereg.py',
        'scripts/verify_exact_scaling_arm_selection.py',
    ]
    supporting_paths = [
        'scripts/verify_muse_gauges_live.py',
    ]
    runtime_dependencies = {
        'mlx_vlm': {
            'distribution': 'mlx-vlm',
            'version': mlx_vlm_version,
            'package': 'mlx_vlm',
            'purelib': str(purelib),
            'upstream_commit': mlx_vlm_commit,
            'files': runtime_files,
        },
    }
    source_paths = sorted(
        p.relative_to(ROOT).as_posix()
        for p in (ROOT / 'siliquant').rglob('*.py')
        if '.git' not in p.parts
    )
    source_paths += [
        'eval/data/source/wikitext/wikitext-2-raw-v1/validation-00000-of-00001.parquet',
        'eval/data/source/wikitext/wikitext-2-raw-v1/test-00000-of-00001.parquet',
    ]
    evidence_paths = [
        'scripts/probe_power2_floor_ceil_gauges.py',
        'scripts/probe_power2_gauges.py',
        'receipts/power2-floor-ceil-probe-layer0-3.json',
        'receipts/power2-floor-ceil-probe-layer0-3.log',
        'receipts/power2-gauge-probe-layer0-3.json',
        'receipts/power2-gauge-probe-layer0-3.log',
        'verification/independent/gate10-floor-ceil-2026-12-20/gate10_advocate_check.py',
        'verification/independent/gate10-floor-ceil-2026-12-20/gate10_result_I-B.json',
        'verification/independent/gate10-floor-ceil-2026-12-20/gate10_result_I-O-B.json',
        'verification/independent/gate10-floor-ceil-2026-12-20/gate10_result_I-B-Werror.json',
        'verification/independent/gate10-floor-ceil-2026-12-20/README.md',
        'verification/independent/gate10-floor-ceil-2026-12-20/SHA256SUMS',
        'verification/AUDIT_LOG.md',
        'cartography/frontier_portals.md',
        'verification/exact-scaling/test_prepare_exact.py',
        'verification/exact-scaling/test_prepare_integrity.py',
        'verification/exact-scaling/test_prepare_atomic_metadata.py',
        'verification/exact-scaling/test_overlap_replay.py',
        'verification/exact-scaling/test_prereg_chain.py',
        'verification/exact-scaling/test_prepare_plan_integrity.py',
        'verification/exact-scaling/test_metadata_json_escapes.py',
        'verification/exact-scaling/test_image_path_validation.py',
        'verification/exact-scaling/test_deterministic_images.py',
        'verification/exact-scaling/test_publication_recovery.py',
        'verification/exact-scaling/test_mandatory_plan_sha256.py',
    ]
    plan = {
        'schema': 'muse-glimmer-15-exact-scaling-plan-v2',
        'status': 'FROZEN_BEFORE_DATA',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'local_only': True,
        'paid_cloud_runs_allowed': False,
        'publish_or_upload_authorized': False,
        'custom_metal_before_tier1': False,
        'owner_rulings': {
            'recorded_utc': datetime.now(timezone.utc).isoformat(),
            'source': 'Owner chat ruling after two static adversarial reviews; implementation details delegated to the lead.',
            'selection_metric': 'LAYER_OUTPUT_MSE_AGAINST_COMMON_ORIGINAL_BF16_OUTPUT',
            'relative_tie_formula': 'abs(a-b) <= 1e-12 * max(1, abs(a), abs(b))',
            'relative_tie_threshold': 1e-12,
            'tie_preference': ['no_gauge', 'floor', 'ceil'],
            'failure_rule': 'ANY failed required check halts with no selected arm and a failure status; failure receipts never compare as PASS.',
        },
        'pareto_drq_allowed': False,
        'full_tier1_build_allowed': False,
        'model_outputs_before_fresh_data_manifest': False,
        'random_seed': parent['random_seed'],
        'plan_integrity': {
            'external_plan_sha256_required': True,
            'self_hash_embedded': False,
            'script_pin_count': 3,
            'rule': 'The caller supplies the current plan SHA-256; the plan does not contain its own hash.',
        },
        'script_files': [record(path) for path in script_paths],
        'supporting_script_files': [record(path) for path in supporting_paths],
        'runtime_dependencies': runtime_dependencies,
        'external_dependencies': {
            'siliquant_checkout': {
                'path': 'siliquant',
                'repository': 'Moissanite-Labs/siliquant',
                'revision': parent['upstream_commits']['siliquant'],
                'tracked_in_this_repository': False,
                'required_for': 'Frozen harness imports, including siliquant.codecs.sloane_had16; restore the pinned clean checkout before running.',
                'live_revision_and_clean_status_required': True,
            },
            'model_checkouts': 'models/bf16 is a file export, not a nested git checkout. The repository/revision declaration is cross-checked against the pinned calibration receipt; live key placement is checked against model.safetensors.index.json and every used BF16 tensor is SHA-256 verified before use and again before PASS. No local git-checkout claim is made.',
            'parent_source_files': 'Integrity pins for the pinned nested siliquant checkout and source WikiText files; these are not represented as tracked files in this repository.',
        },
        'parent_preregistration': record('prereg_muse_glimmer_15_m1max.json'),
        'parent_data_files': parent['files'],
        'parent_source_files': [record(path) for path in source_paths],
        'evidence': [record(path) for path in evidence_paths],
        'model_repositories': parent['model_repositories'],
        'tokenizer_sha256': parent['tokenizer_sha256'],
        'upstream_commits': parent['upstream_commits'],
        'tier1_allocation': parent['tier1_allocation'],
        'publish_gates': parent['publish_gates'],
        'memory_safety': parent['memory_safety'],
        'held_out': parent['held_out'],
        'model_integrity': {
            'calibration_receipt': record('receipts/calibrate-layers0-3-text.json'),
            'embed_full_key_sha256': calibrate['embed']['full_key_sha256'],
            'model_config': record('models/bf16/config.json'),
            'model_index': record('models/bf16/model.safetensors.index.json'),
            'tokenizer': record('models/bf16/tokenizer.json'),
            'layer_tensor_sha256_source': 'receipts/calibrate-layers0-3-text.json#/layers/0..3/tensors',
        },
        'required_receipts': {
            'prereg_verification': 'receipts/exact-scaling-prereg-verification.json',
        },
        'generated_input_integrity': {
            'data_manifest_and_prereg_receipt_git_tracked_clean_required': True,
            'prereg_mode_receipts_git_tracked_clean_required': True,
            'plan_and_scripts_git_tracked_clean_required': True,
            'record_git_head': True,
            'runtime_source_pins_verified_before_import': True,
            'live_model_tensor_sha256_required': True,
            'prereg_receipt_schema': 'muse-glimmer-15-exact-scaling-verifier-receipt-v2',
            'rule': 'After the plan commit, commit the fresh data manifest, all three independent mode receipts, and the final passing compare receipt before arm selection. The runner recomputes their bytes, measurement digest, and hashes and requires them to be tracked and clean at the current HEAD.',
        },
        'fresh_calibration': {
            'root': 'eval/exact-scaling-calibration',
            'data_manifest': 'prereg_exact_scaling_data_v2.json',
            'expected_files': 36,
            'calibration': {
                'wikitext_validation_passages': 16,
                'python_files': 16,
                'multi_turn_tool_traces': 16,
                'synthetic_ocr_chart_images': 16,
            },
            'wikitext_selection': '16 fresh validation rows after the parent rows; normalized text excludes parent calibration and all source test rows; token minimum 24 and normalized length minimum 80.',
            'wikitext_selection_independent_replay_required': True,
            'wikitext_tokenizer_reencode_required': True,
            'overlap_metric_keys': [
                'wikitext_norms', 'wikitext_exact_text_hashes', 'python_paths', 'python_hashes',
                'tool_ids', 'tool_normalized_content', 'image_ids', 'image_hashes',
            ],
            'overlap_rules': {
                'wikitext_exact_text_hashes': 'SHA-256 of exact raw UTF-8 text replaces the vacuous split-namespaced source-row comparison.',
                'held_out_wikitext_mapping': 'Reconstruct source ranges, token count, decoded text hash, and roundtrip flag from metadata and raw source rows; compare the decoded hash with the actual held-out text by SHA-256 only.',
                'held_out_python_mapping': 'Require contiguous source ranges and recompute original-source and frozen-copy hashes from pinned bytes.',
                'tool_normalized_content': 'Held-out normalized overlap is zero only when extracted fresh and held-out function-name sets are disjoint, proving full normalized rows cannot match.',
            },
            'publication': {
                'staged_directory_required': True,
                'rollback_on_partial_failure': True,
                'journaled_crash_recovery_required': True,
                'atomic_two_name_rename_claimed': False,
                'failure_receipt_required': True,
                'direct_writes_to_frozen_root_allowed': False,
            },
            'python_selection': 'First 16 deterministic post-parent source files with hashes new to both parent splits and unique within the fresh split; duplicate content is skipped.',
            'trace_selection': 'Fresh indices 100..115 with new IDs and normalized content.',
            'image_selection': 'Fresh indices 100..115; eight OCR and eight chart images; chart bars must fit inside the canvas.',
            'image_generation': 'Fixed 5x7 bitmap glyphs and RGB scanlines with filter 0; PNG zlib streams use fixed uncompressed DEFLATE blocks so system fonts, Pillow, and zlib versions cannot change bytes.',
            'held_out_policy': {
                'parent_files_hashed_only': True,
                'metadata_only_disjointness_reads': True,
                'held_out_token_ids_parsed': False,
                'held_out_tool_messages_parsed': False,
                'held_out_image_expected_answers_parsed': False,
                'held_out_actual_wikitext_read': 'SHA-256 only',
                'prompt_contents_parsed_as_model_inputs': False,
                'held_out_used_for_arm_selection': False,
                'final_quality_eval_path': 'eval/data/heldout',
            },
        },
        'arm_selection': {
            'scope': 'FRESH_ARM_SELECTION_LAYERS_0_AND_3_ONLY_NOT_A_TIER1_BUILD',
            'layers': [0, 3],
            'candidate_arms': ['no_gauge', 'floor', 'ceil'],
            'tie_preference': ['no_gauge', 'floor', 'ceil'],
            'input_source': 'eval/exact-scaling-calibration/wikitext.jsonl only',
            'input_passages': 16,
            'gauge_rule': {
                'source': 'Frozen harness clamped arbitrary d_f64 from real layer weights',
                'floor': '2**clip(floor(log2(d)), -4, +4)',
                'ceil': '2**clip(ceil(log2(d)), -4, +4)',
                'compute_dtype': 'FP64 then FP32 powers of two',
                'geometry': 'D_v v_proj rows and matching o_proj columns; D_mlp up_proj rows and down_proj columns; gate rows untouched',
                'full_g1_included': False,
                'u128_included': False,
                'online_fwht_included': False,
            },
            'execution_sequence': [
                'Verify every plan, data, script, model, and independent-receipt pin before loading model weights.',
                'Phase 1 completes all unquantized BF16/FP32 parity, BF16 storage, nonidentity, no-op, arbitrary-d, and wrong-geometry checks on both layers 0 and 3 before any quantization.',
                'Any failed required check in Phase 1 stops with no selected arm and a failure receipt.',
                'Phase 2 reloads one DecoderLayer at a time for identical MLX quantization, quantized forwards, and common-reference output MSE.',
                'Any failed required check in Phase 2 stops with no selected arm and a failure receipt.',
                'Select an arm only when every required check passes and at least one arm is eligible.',
            ],
            'failure_rule': 'ANY failed required check halts the run with selected_arm null and a failure status. Three failure receipts never compare as PASS.',
            'parity': {
                'references': ['original BF16 forward', 'original FP32 forward'],
                'bf16_max_abs_threshold': 0.02,
                'fp32_max_abs_threshold': 0.0001,
                'no_gauge_required_exactly_zero': True,
                'candidate_threshold_rule': 'Each floor/ceil arm must pass both original reference thresholds to be eligible.',
                'quantized_bf16_max_abs_threshold': 0.02,
                'bitexact_storage_required': True,
            },
            'quantization': {
                'library': 'MLX mx.quantize and mx.dequantize',
                'bits': 6,
                'group_size': 64,
                'mode': 'affine',
                'axis': -1,
                'input_dtype': 'BF16',
                'targets': [
                    'self_attn.o_proj.weight',
                    'mlp.up_proj.weight',
                    'mlp.down_proj.weight',
                ],
                'same_settings_for_every_arm': True,
            },
            'selection_metric': {
                'error': 'FP64 squared error of quantized layer output versus original unquantized no-gauge BF16 layer output',
                'reference': 'The same original BF16 output for every arm at each layer',
                'aggregate': 'Sum over layers 0 and 3, all 16 fresh WikiText passages, every token, and all 6656 hidden elements',
                'denominator': '2 * total_tokens * 6656 across both layers; total_tokens * 6656 per layer',
                'total_tokens_rule': 'Sum of token counts for the 16 fresh WikiText passages; re-encoded token counts must match the frozen data',
                'metric': 'global_squared_error_fp64 / (2 * total_tokens * 6656)',
                'weight_tensor_mse': 'Diagnostic only; never used for arm selection',
                'selection': 'Lowest metric among eligible arms; relative ties use candidate_arms order',
                'relative_tie_formula': 'abs(a-b) <= 1e-12 * max(1, abs(a), abs(b))',
                'relative_tie_threshold': 1e-12,
                'tie_break': 'Compute the numeric minimum among eligible arms, include every arm satisfying relative_tie(value, minimum), then choose candidate_arms order within that set.',
                'no_eligible_arm_rule': 'Stop with NO_ELIGIBLE_ARM when no required check failed but no arm is eligible; do not build or publish.',
            },
            'controls': {
                'noop_bf16_exactly_zero': True,
                'floor_and_ceil_d_v_and_d_mlp_nonidentity': True,
                'bitexact_storage_all_transformed_tensors': True,
                'arbitrary_d_combined_bf16_must_exceed': 0.02,
                'wrong_geometry_bf16_must_exceed': 0.02,
                'global_controls_must_pass': True,
                'global_control_scope': 'Nonidentity, BF16 storage, no-op, arbitrary-d, wrong-geometry, and every required parity check on both layers.',
                'any_required_check_failure_halts_run': True,
            },
            'memory': {
                'streaming': 'O(1 layer)',
                'max_resident_decoder_layers': 1,
                'peak_rss_max_bytes': 8589934592,
                'peak_rss_scope': 'DARWIN_RUSAGE_SELF_HIGH_WATER_MARK; not a direct Metal unified-memory measurement',
                'full_model_instantiated': False,
            },
            'output': {
                'receipt': 'receipts/exact-scaling-arm-selection.json',
                'exclusive_writes': True,
                'three_isolated_modes_required': True,
                'mode_labels': ['I-B', 'I-O-B', 'I-B-Werror'],
                'pass_status': 'PASS_ARM_SELECTION_ONLY_NOT_TIER1_BUILD',
                'failure_receipt_schema': 'muse-glimmer-15-exact-scaling-arm-selection-failure-v2',
                'exact_measurement_keys_required': True,
                'compare_measurement_objects': True,
                'compare_requires_distinct_receipt_paths': True,
                'compare_pass_receipts_only': True,
                'compare_requires_empty_failed_required_checks': True,
                'compare_rebinds_current_plan_data_prereg_and_git_head': True,
                'compare_recomputes_metrics_and_selected_arm': True,
                'atomic_exclusive_receipt_publication': True,
                'log_written_before_receipt': True,
            },
        },
        'scope_limits': [
            'Fresh calibration and arm selection only; no full Tier 1 build is authorized by this plan.',
            'The parent 6.51 bpw allocation and all G0-G6 publish gates remain unchanged, including G1.',
            'Full G1 and U128 are omitted as gauge arms, not removed from publish gates.',
            'No held-out prompt is used as a model input or for arm selection.',
            'No Pareto, DRQ, custom Metal, paid cloud, fine-tuning, or publish/upload run is allowed.',
        ],
    }
    payload = (json.dumps(plan, indent=2, sort_keys=True, ensure_ascii=False) + '\n').encode('utf-8')
    with PLAN.open('xb') as handle:
        handle.write(payload)
    print(json.dumps({
        'path': str(PLAN),
        'bytes': len(payload),
        'sha256': hashlib.sha256(payload).hexdigest(),
        'script_files': len(plan['script_files']),
        'supporting_script_files': len(plan['supporting_script_files']),
        'runtime_dependency_files': len(runtime_files),
        'parent_source_files': len(plan['parent_source_files']),
        'evidence_files': len(plan['evidence']),
        'parent_data_files': len(plan['parent_data_files']),
    }, indent=2, sort_keys=True))


main()
