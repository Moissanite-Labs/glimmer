import copy
import importlib.util
import json
from pathlib import Path

path = Path(__file__).resolve().parents[2] / 'scripts' / 'prepare_exact_scaling_data.py'
spec = importlib.util.spec_from_file_location('prepare_exact_integrity', path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def expect_failure(operation, text):
    try:
        operation()
    except RuntimeError as error:
        mod.require(text in str(error), f'wrong failure: {error}')
        return
    raise RuntimeError(f'operation did not fail: {text}')


plan = mod.load_json(mod.DEFAULT_PLAN)
valid = mod.verify_supporting_script_pins(plan)
mod.require(valid == mod.EXPECTED_SUPPORTING_PATHS, 'valid supporting pin set')

changed = copy.deepcopy(plan)
changed['supporting_script_files'][0]['sha256'] = '0' * 64
expect_failure(lambda: mod.verify_supporting_script_pins(changed), 'SHA-256 changed')

duplicate = copy.deepcopy(plan)
record = duplicate['supporting_script_files'][0]
duplicate['supporting_script_files'].append(copy.deepcopy(record))
expect_failure(lambda: mod.verify_supporting_script_pins(duplicate), 'duplicate supporting script')

unsafe = copy.deepcopy(plan)
unsafe['supporting_script_files'][0]['path'] = '../escape'
expect_failure(lambda: mod.verify_supporting_script_pins(unsafe), 'path')

missing = copy.deepcopy(plan)
missing['supporting_script_files'] = []
expect_failure(lambda: mod.verify_supporting_script_pins(missing), 'supporting_script_files')

bad_bytes = copy.deepcopy(plan)
bad_bytes['supporting_script_files'][0]['bytes'] = True
expect_failure(lambda: mod.verify_supporting_script_pins(bad_bytes), 'byte count')

print(json.dumps({
    'status': 'PASS',
    'valid_supporting_pins': len(valid),
    'changed_hash_rejected': True,
    'duplicate_rejected': True,
    'unsafe_path_rejected': True,
    'missing_pin_rejected': True,
    'boolean_byte_count_rejected': True,
    'project_writes': 0,
}, sort_keys=True))
