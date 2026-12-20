import importlib.util
import json
import shutil
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

V = load('verifier_overlap_replay', PROJECT / 'verification/verify_exact_scaling_prereg.py')
P = load('preparation_overlap_replay', PROJECT / 'scripts/prepare_exact_scaling_data.py')
ORIGINAL_ROOT = V.ROOT
plan = V.load_json(V.DEFAULT_PLAN)
parent = V.load_json(V.PARENT_PATH)
parent_hashes = {}
for record in plan['parent_data_files']:
    relative, actual = V.verify_file_record(record)
    parent_hashes[relative] = actual
source_hashes = {}
for record in plan['parent_source_files']:
    relative, actual = V.verify_file_record(record)
    source_hashes[relative] = actual['sha256']

tokenizer = V.Tokenizer.from_file(str(V.TOKENIZER_PATH))
wiki_rows, wiki_payload, wiki_overlap, total_tokens = P.prepare_wikitext(tokenizer)
python_payloads, python_overlap = P.prepare_python(parent)
trace_payload, trace_overlap = P.prepare_traces()
image_payloads, image_overlap = P.prepare_images(parent)
payloads = {
    'eval/exact-scaling-calibration/wikitext.jsonl': wiki_payload,
    'eval/exact-scaling-calibration/tool_traces.jsonl': trace_payload,
}
payloads.update(python_payloads)
payloads.update(image_payloads)
V.require(len(payloads) == 36, 'payload count')
fresh_hashes = {
    relative: {'bytes': len(payload), 'sha256': V.sha256_bytes(payload)}
    for relative, payload in payloads.items()
}


def expect_failure(operation, text):
    try:
        operation()
    except RuntimeError as error:
        V.require(text in str(error), f'wrong failure: {error}')
        return
    raise RuntimeError(f'operation did not fail: {text}')


with tempfile.TemporaryDirectory(prefix='overlap-replay-') as temporary:
    root = Path(temporary)
    (root / 'eval').mkdir()
    shutil.copytree(ORIGINAL_ROOT / 'eval' / 'data', root / 'eval' / 'data')
    for relative, payload in payloads.items():
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
    V.ROOT = root
    V.FRESH_ROOT = root / 'eval' / 'exact-scaling-calibration'
    overlap, counts, total, evidence = V.recompute_overlap(
        fresh_hashes, parent_hashes, source_hashes, parent, tokenizer
    )
    V.require(total == total_tokens == 2391, 'token total')
    V.require(counts == V.CALIBRATION_KEYS, 'calibration counts')
    V.require(evidence['fresh_wikitext_selection_replayed'] is True
              and evidence['held_wikitext_mapping_reconstructed'] is True
              and evidence['held_python_ranges_verified'] is True
              and evidence['held_out_token_ids_parsed'] is False,
              'replay evidence')
    for side in overlap.values():
        V.require(side['total'] == 0, 'nonzero overlap')

    wiki_path = V.FRESH_ROOT / 'wikitext.jsonl'
    original_wiki = wiki_path.read_bytes()
    rows = [json.loads(line) for line in original_wiki.splitlines() if line]
    rows[0]['tokens'] += 1
    wiki_path.write_text(''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows))
    expect_failure(
        lambda: V.recompute_overlap(fresh_hashes, parent_hashes, source_hashes, parent, tokenizer),
        'independent selection replay',
    )
    wiki_path.write_bytes(original_wiki)

    tool_path = V.FRESH_ROOT / 'tool_traces.jsonl'
    original_tools = tool_path.read_bytes()
    tool_path.write_bytes(original_tools.replace(b'synthetic_archive_weather', b'synthetic_weather'))
    expect_failure(
        lambda: V.recompute_overlap(fresh_hashes, parent_hashes, source_hashes, parent, tokenizer),
        'fresh tool function names differ',
    )
    tool_path.write_bytes(original_tools)

print(json.dumps({
    'status': 'PASS',
    'fresh_files': len(payloads),
    'wiki_rows': len(wiki_rows),
    'total_tokens': total,
    'parent_files_hashed': len(parent_hashes),
    'source_files_hashed': len(source_hashes),
    'overlap_totals': {side: values['total'] for side, values in overlap.items()},
    'selection_replayed': evidence['fresh_wikitext_selection_replayed'],
    'held_wikitext_mapping_reconstructed': evidence['held_wikitext_mapping_reconstructed'],
    'held_wikitext_decoded_sha256': evidence['held_wikitext_decoded_sha256'],
    'held_python_ranges_verified': evidence['held_python_ranges_verified'],
    'held_out_token_ids_parsed': evidence['held_out_token_ids_parsed'],
    'token_tamper_rejected': True,
    'tool_name_tamper_rejected': True,
    'model_weights_loaded': False,
    'project_writes': 0,
}, sort_keys=True))
