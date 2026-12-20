import importlib.util
import json
import struct
import tempfile
from pathlib import Path

path = Path(__file__).resolve().parents[2] / 'scripts' / 'prepare_exact_scaling_data.py'
spec = importlib.util.spec_from_file_location('prepare_exact', path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def png_size(payload):
    """Stdlib-only PNG geometry check (no PIL)."""
    require(payload[:8] == b'\x89PNG\r\n\x1a\n', 'PNG signature')
    length, tag = struct.unpack('>I4s', payload[8:16])
    require(tag == b'IHDR' and length == 13, 'first chunk must be IHDR')
    width, height, depth, color = struct.unpack('>IIBB', payload[16:26])
    require((depth, color) == (8, 2), 'IHDR must be 8-bit RGB')
    return width, height


for index in range(101, 116, 2):
    base = [11 + index, 17 + 2 * index, 23 + 3 * index, 29 + 4 * index]
    shift = (index - 100) % 4
    values = base[shift:] + base[:shift]
    payload = mod.make_image((640, 480), [f'CHART {index}', 'A B C D'], values)
    require(png_size(payload) == (640, 480), 'chart size')
    scale = min(5.0, (480 - 45 - 30) / max(values))
    require(all(480 - 45 - max(1, round(v * scale)) >= 30 for v in values), 'chart top margin')
    require(payload[:8] == b'\x89PNG\r\n\x1a\n', 'chart PNG signature')
    require(mod.make_image((640, 480), [f'CHART {index}', 'A B C D'], values) == payload,
            'chart bytes are not deterministic')

zero = {'cal': {k: 0 for k in mod.OVERLAP_KEYS}, 'held': {k: 0 for k in mod.OVERLAP_KEYS}}
result = mod.combine_overlap([zero])
require(result['against_parent_calibration']['total'] == 0, 'zero overlap')
bad = {'cal': {k: 0 for k in mod.OVERLAP_KEYS}, 'held': {k: 0 for k in mod.OVERLAP_KEYS}}
bad['held']['image_ids'] = 1
try:
    mod.combine_overlap([bad])
except RuntimeError:
    pass
else:
    raise RuntimeError('nonzero overlap was accepted')

with tempfile.TemporaryDirectory() as tmp:
    p = Path(tmp) / 'x'
    mod.write_exclusive(p, b'one')
    try:
        mod.write_exclusive(p, b'two')
    except RuntimeError:
        pass
    else:
        raise RuntimeError('exclusive overwrite was accepted')
    require(p.read_bytes() == b'one', 'exclusive content changed')

parent = mod.load_json(mod.PARENT_PATH)
tokenizer = mod.Tokenizer.from_file(str(mod.TOKENIZER_PATH))
wiki_rows, wiki_payload, wiki_overlap, total_tokens = mod.prepare_wikitext(tokenizer)
python_payloads, python_overlap = mod.prepare_python(parent)
trace_payload, trace_overlap = mod.prepare_traces()
image_payloads, image_overlap = mod.prepare_images(parent)
require(len(wiki_rows) == 16, 'wiki count')
require(len(python_payloads) == 17, 'python payload count')
require(len(image_payloads) == 17, 'image payload count')
require(not mod.EXPECTED_DATA_ROOT.exists(), 'data root created during static test')
require(not mod.DEFAULT_DATA_MANIFEST.exists(), 'data manifest created during static test')
print(json.dumps({
    'status': 'STATIC_PASS',
    'wiki_rows': len(wiki_rows),
    'wiki_tokens': total_tokens,
    'python_payloads': len(python_payloads),
    'image_payloads': len(image_payloads),
    'trace_bytes': len(trace_payload),
    'data_root_created': False,
    'chart_cases': 8,
    'exclusive_write': 'PASS',
    'overlap_must_fail': 'PASS',
    'python_source_indices': [row['source_index'] for row in json.loads(python_payloads['eval/exact-scaling-calibration/python_manifest.json'])],
}, sort_keys=True))
