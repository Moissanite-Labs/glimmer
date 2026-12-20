import copy
import importlib.util
import json
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

A = load('arm_chain_test', ROOT / 'scripts/verify_exact_scaling_arm_selection.py')
V = load('verifier_chain_test', ROOT / 'verification/verify_exact_scaling_prereg.py')
PLAN = '0' * 64
DATA = '3' * 64
LABELS = ('I-B', 'I-O-B', 'I-B-Werror')


def environment(label):
    expected = A.MODE_LABEL_FLAGS[label]
    return {
        'sys_flags': {**{key: int(value) for key, value in A.COMMON_MODE_FLAGS.items()},
                      'optimize': int(expected['optimize'])},
        'sys_warnoptions': ['error'] if expected['error_warnings'] else [],
    }


def zero_overlap():
    result = {}
    for side in A.OVERLAP_SIDES:
        values = {key: 0 for key in A.OVERLAP_KEYS}
        values['total'] = 0
        result[side] = values
    return result


def data_measurement():
    measurement = {
        'schema': V.MEASUREMENT_SCHEMA,
        'mode': 'data',
        'status': 'PASS',
        'plan_sha256': PLAN,
        'parent_preregistration_sha256': '1' * 64,
        'tokenizer_sha256': '2' * 64,
        'script_files_verified': 3,
        'supporting_script_files_verified': 1,
        'model_integrity_files_verified': 4,
        'runtime_dependency_files_verified': 1919,
        'arm_selection_semantics_verified': True,
        'parent_source_files_verified': 440,
        'evidence_files_verified': 14,
        'parent_files_hashed': 68,
        'held_out_files_hashed_only': 29,
        'held_out_prompt_contents_parsed_as_model_inputs': False,
        'held_out_used_for_arm_selection': False,
        'plan_sha256_argument_checked': True,
        'data_manifest_sha256': DATA,
        'model_outputs_generated': False,
        'fresh_files_verified': 36,
        'calibration_counts': A.CALIBRATION_KEYS,
        'fresh_wikitext_token_metadata_total': 2391,
        'measured_overlap': zero_overlap(),
        'held_out_metadata_disjointness_only': True,
        'held_out_prompts_needles_dflash_contents_parsed': False,
        'held_out_token_ids_used_as_model_inputs': False,
        'fresh_wikitext_selection_replayed': True,
        'held_wikitext_mapping_reconstructed': True,
        'held_wikitext_decoded_sha256': '4' * 64,
        'held_python_ranges_verified': True,
        'held_out_token_ids_parsed': False,
        'siliquant_checkout_verified': True,
    }
    A.require(set(measurement) == A.PREREG_DATA_MEASUREMENT_KEYS, 'test data keys')
    A.require(set(measurement) == V.MEASUREMENT_KEYS['data'], 'producer data keys')
    return measurement


def expect_failure(operation, text):
    try:
        operation()
    except RuntimeError as error:
        A.require(text in str(error), f'wrong failure: {error}')
        return
    raise RuntimeError(f'operation did not fail: {text}')


with tempfile.TemporaryDirectory(prefix='prereg-chain-') as temporary:
    root = Path(temporary)
    A.ROOT = root
    A.require_git_tracked_clean = lambda relative: relative
    receipts = root / 'receipts'
    receipts.mkdir()
    measurement = data_measurement()
    paths = []
    hashes = []
    for index, label in enumerate(LABELS):
        relative = f'receipts/mode-{index}.json'
        path = root / relative
        receipt = {
            'schema': V.RECEIPT_SCHEMA,
            'status': 'PASS',
            'mode_label': label,
            'measurement': measurement,
            'environment': environment(label),
            'details': {},
        }
        A.write_exclusive(path, A.json_bytes(receipt))
        paths.append(relative)
        hashes.append(A.sha256_file(path))
    digest = A.sha256_bytes(A.canonical_json_bytes(measurement))
    compare_measurement = {
        'schema': V.MEASUREMENT_SCHEMA,
        'mode': 'compare',
        'status': 'PASS',
        'receipt_count': 3,
        'measurement_mode': 'data',
        'measurement_sha256': digest,
        'measurements_identical': True,
        'informational_environment_and_timestamps_ignored': True,
        'plan_sha256': PLAN,
        'data_manifest_sha256': DATA,
    }
    A.require(set(compare_measurement) == A.PREREG_COMPARE_MEASUREMENT_KEYS,
              'test compare keys')
    final = {
        'schema': V.RECEIPT_SCHEMA,
        'status': 'PASS',
        'mode_label': 'I-B',
        'measurement': compare_measurement,
        'environment': environment('I-B'),
        'details': {
            'compare_receipt_sha256': hashes,
            'compare_receipt_paths': paths,
            'compare_mode_labels': list(LABELS),
        },
    }
    evidence = A.validate_prereg_final_receipt(final, PLAN, DATA)
    A.require(evidence['measurement_sha256'] == digest, 'digest evidence')
    A.require(evidence['mode_receipt_paths'] == paths, 'path evidence')

    wrong_digest = copy.deepcopy(final)
    wrong_digest['measurement']['measurement_sha256'] = 'f' * 64
    expect_failure(lambda: A.validate_prereg_final_receipt(wrong_digest, PLAN, DATA), 'digest')

    repeated = copy.deepcopy(final)
    repeated['details']['compare_receipt_paths'][1] = paths[0]
    expect_failure(lambda: A.validate_prereg_final_receipt(repeated, PLAN, DATA), 'distinct')

    minimal = {'schema': V.RECEIPT_SCHEMA, 'status': 'PASS'}
    expect_failure(lambda: A.validate_prereg_final_receipt(minimal, PLAN, DATA), 'keys')

    (root / paths[0]).write_bytes(b'{}')
    expect_failure(lambda: A.validate_prereg_final_receipt(final, PLAN, DATA), 'hash changed')

print(json.dumps({
    'status': 'PASS',
    'producer_consumer_data_keys_match': True,
    'mode_receipts_validated': 3,
    'measurement_digest_recomputed': True,
    'wrong_digest_rejected': True,
    'repeated_path_rejected': True,
    'minimal_pass_rejected': True,
    'tampered_receipt_rejected': True,
    'git_queries': 0,
    'model_weights_loaded': False,
    'project_writes': 0,
}, sort_keys=True))
