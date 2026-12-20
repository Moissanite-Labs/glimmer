import importlib.util
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    'prepare_image_paths', PROJECT / 'scripts' / 'prepare_exact_scaling_data.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def expect_failure(operation, text):
    try:
        operation()
    except RuntimeError as error:
        mod.require(text in str(error), f'wrong failure: {error}')
        return
    raise RuntimeError(f'operation did not fail: {text}')


parent = mod.load_json(mod.PARENT_PATH)
original_load_jsonl = mod.load_jsonl
original_load_image_metadata = mod.load_image_metadata

# Positive control: the real metadata paths validate and hash cleanly.
payloads, overlap = mod.prepare_images(parent)
mod.require(len(payloads) == 17, 'positive control payload count')

BAD_PATHS = [
    '../escape.png',
    '/absolute.png',
    'eval/data/heldout/images/../../escape.png',
    'images\\backslash.png',
    'C:/drive.png',
    './images/dot.png',
]

try:
    # Calibration metadata paths (read through load_jsonl) are validated.
    for bad in BAD_PATHS:
        def malicious_cal_records(path, bad=bad):
            rows = original_load_jsonl(path)
            rows[0] = dict(rows[0])
            rows[0]['path'] = bad
            return rows
        mod.load_jsonl = malicious_cal_records
        expect_failure(lambda: mod.prepare_images(parent), 'path')
    mod.load_jsonl = original_load_jsonl

    # Held-out metadata paths (read through load_image_metadata) are validated.
    for bad in BAD_PATHS:
        def malicious_held_records(path, bad=bad):
            rows = original_load_image_metadata(path)
            rows[0] = {'id': rows[0]['id'], 'path': bad}
            return rows
        mod.load_image_metadata = malicious_held_records
        expect_failure(lambda: mod.prepare_images(parent), 'path')
    mod.load_image_metadata = original_load_image_metadata
finally:
    mod.load_jsonl = original_load_jsonl
    mod.load_image_metadata = original_load_image_metadata

# The readers are restored and the real preparation still succeeds.
payloads, overlap = mod.prepare_images(parent)
mod.require(len(payloads) == 17, 'restored payload count')

print(json.dumps({
    'status': 'PASS',
    'positive_control_payloads': len(payloads),
    'calibration_path_escapes_rejected': len(BAD_PATHS),
    'heldout_path_escapes_rejected': len(BAD_PATHS),
    'bad_paths': BAD_PATHS,
    'model_weights_loaded': False,
    'project_writes': 0,
}, sort_keys=True))
