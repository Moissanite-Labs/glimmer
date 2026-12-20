import argparse
import hashlib
import importlib.util
import json
import tempfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / 'scripts' / 'prepare_exact_scaling_data.py'
spec = importlib.util.spec_from_file_location('prepare_atomic_metadata', SOURCE)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
PROJECT = mod.ROOT


def expect_failure(operation, text):
    try:
        operation()
    except RuntimeError as error:
        mod.require(text in str(error), f'wrong failure: {error}')
        return
    raise RuntimeError(f'operation did not fail: {text}')


held = PROJECT / 'eval' / 'data' / 'heldout'
wiki_path = held / 'wikitext_tokens.json'
prefix, token_count = mod.load_metadata_prefix(wiki_path)
mod.require(token_count == 32768, 'wiki token_count')
mod.require(len(prefix.encode('utf-8')) < wiki_path.stat().st_size, 'wiki prefix read too much')
mod.require('token_ids' not in prefix, 'wiki token_ids parsed')
wiki_rows = mod.load_metadata_array(wiki_path, 'source_rows')
mod.require(len(wiki_rows) == 262, 'wiki metadata rows')
python_path = held / 'python_tokens.json'
python_prefix, python_token_count = mod.load_metadata_prefix(python_path)
mod.require(python_token_count == 8192, 'python token_count')
mod.require(len(python_prefix.encode('utf-8')) < python_path.stat().st_size, 'python prefix read too much')
python_rows = mod.load_metadata_array(python_path, 'sources')
mod.require(len(python_rows) == 16, 'python metadata rows')
images = mod.load_image_metadata(held / 'images.jsonl')
mod.require(len(images) == 4 and all(set(row) == {'id', 'path'} for row in images),
            'image metadata fields')
tools = mod.load_tool_metadata(held / 'tool_traces.jsonl')
mod.require(len(tools) == 12 and all(set(row) == {'id', 'tool_names'} for row in tools),
            'tool metadata fields')
mod.require({name for row in tools for name in row['tool_names']} == {'synthetic_weather'},
            'tool names')


def payloads():
    return {
        f'eval/exact-scaling-calibration/file-{index:02d}.txt': f'payload-{index}\n'.encode()
        for index in range(36)
    }


def configure(root):
    mod.ROOT = root
    mod.EXPECTED_DATA_ROOT = root / 'eval' / 'exact-scaling-calibration'
    (root / 'eval').mkdir(parents=True)
    (root / 'receipts').mkdir()
    plan = root / 'plan.json'
    plan.write_bytes(b'plan\n')
    return plan, hashlib.sha256(plan.read_bytes()).hexdigest()


with tempfile.TemporaryDirectory(prefix='prepare-atomic-') as temporary:
    base = Path(temporary)
    bad = base / 'bad.json'
    bad.write_text('{\n  "source_rows": [{"source_row": 1, "source_row": 2}],\n  "token_count": 1,\n  "token_ids": [99]\n}\n')
    expect_failure(lambda: mod.load_metadata_array(bad, 'source_rows'), 'duplicate JSON key')
    missing = base / 'missing.json'
    missing.write_text('{"source_rows": []}\n')
    expect_failure(lambda: mod.load_metadata_prefix(missing), 'token_count marker missing')

    success = base / 'success'
    success.mkdir()
    plan, plan_sha = configure(success)
    manifest = success / 'prereg_exact_scaling_data_v2.json'
    result = mod.publish_data(payloads(), b'{"status":"test"}\n', plan, plan_sha, manifest)
    mod.require(result == 36, 'publish count')
    mod.require(len(list(mod.EXPECTED_DATA_ROOT.rglob('*.txt'))) == 36, 'published files')
    mod.require(manifest.read_bytes() == b'{"status":"test"}\n', 'published manifest')
    mod.require(not list((success / 'eval').glob('.exact-scaling-staging-*')), 'success staging residue')

    rollback = base / 'rollback'
    rollback.mkdir()
    plan, plan_sha = configure(rollback)
    manifest = rollback / 'prereg_exact_scaling_data_v2.json'
    original_link = mod.os.link
    def failed_link(source, destination):
        raise RuntimeError('injected link failure')
    mod.os.link = failed_link
    try:
        expect_failure(
            lambda: mod.publish_data(payloads(), b'{"status":"test"}\n', plan, plan_sha, manifest),
            'injected link failure',
        )
    finally:
        mod.os.link = original_link
    mod.require(not mod.EXPECTED_DATA_ROOT.exists(), 'rollback root remains')
    mod.require(not manifest.exists(), 'rollback manifest remains')
    mod.require(not list((rollback / 'eval').glob('.exact-scaling-staging-*')), 'rollback staging residue')
    args = argparse.Namespace(plan=plan, plan_sha256=plan_sha, data_manifest=manifest)
    receipt_path = mod.write_failure_receipt(args, RuntimeError('boom'))
    receipt = json.loads(receipt_path.read_text())
    mod.require(receipt['status'] == 'FAIL_DATA_PREPARATION', 'failure receipt status')
    mod.require(receipt['data_root_exists'] is False and receipt['data_manifest_exists'] is False,
                'failure receipt paths')
    mod.require(receipt['staging_directories'] == [], 'failure receipt staging')

print(json.dumps({
    'status': 'PASS',
    'wiki_metadata_rows': len(wiki_rows),
    'wiki_prefix_bytes': len(prefix.encode('utf-8')),
    'wiki_file_bytes': wiki_path.stat().st_size,
    'python_metadata_rows': len(python_rows),
    'python_prefix_bytes': len(python_prefix.encode('utf-8')),
    'python_file_bytes': python_path.stat().st_size,
    'image_fields': ['id', 'path'],
    'tool_fields': ['id', 'tool_names'],
    'duplicate_metadata_rejected': True,
    'missing_token_count_rejected': True,
    'staged_publish_files': 36,
    'injected_link_rollback': True,
    'failure_receipt': True,
    'model_weights_loaded': False,
    'project_writes': 0,
}, sort_keys=True))
