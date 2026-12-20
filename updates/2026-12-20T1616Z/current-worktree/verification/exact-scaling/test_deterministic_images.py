import importlib.util
import json
import struct
import zlib
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    'prepare_deterministic_images', PROJECT / 'scripts' / 'prepare_exact_scaling_data.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def expect_failure(operation, text):
    try:
        operation()
    except RuntimeError as error:
        require(text in str(error), f'wrong failure: {error}')
        return
    raise RuntimeError(f'operation did not fail: {text}')


def decode_png(payload):
    """Stdlib-only PNG decode: returns (width, height, rgb pixel bytes)."""
    require(payload[:8] == b'\x89PNG\r\n\x1a\n', 'PNG signature')
    offset = 8
    width = height = None
    idat = bytearray()
    saw_iend = False
    while offset < len(payload):
        length, tag = struct.unpack('>I4s', payload[offset:offset + 8])
        body = payload[offset + 8:offset + 8 + length]
        crc = struct.unpack('>I', payload[offset + 8 + length:offset + 12 + length])[0]
        require(zlib.crc32(tag + body) & 0xFFFFFFFF == crc, f'CRC mismatch in {tag}')
        if tag == b'IHDR':
            width, height, depth, color, compression, filter_method, interlace = \
                struct.unpack('>IIBBBBB', body)
            require((depth, color, compression, filter_method, interlace) == (8, 2, 0, 0, 0),
                    'IHDR must be 8-bit RGB, non-interlaced')
        elif tag == b'IDAT':
            idat.extend(body)
        elif tag == b'IEND':
            saw_iend = True
        offset += 12 + length
    require(saw_iend and width is not None, 'PNG chunks incomplete')
    raw = zlib.decompress(bytes(idat))
    stride = width * 3
    require(len(raw) == height * (1 + stride), 'scanline length differs')
    pixels = bytearray()
    for row in range(height):
        require(raw[row * (1 + stride)] == 0, 'scanline filter must be 0')
        pixels.extend(raw[row * (1 + stride) + 1:(row + 1) * (1 + stride)])
    return width, height, bytes(pixels)


def pixel(pixels, width, x, y):
    start = (y * width + x) * 3
    return pixels[start:start + 3]


OCR_ARGS = ((640, 360), ['OCR EXACT SCALING', 'MG15-EXACT-100-10300', 'Synthetic text probe 100'])
OCR_SHA256 = '322b0469f3fdf6fae5c2a6f4369e5ed30db5003aa26d1d3f15d66f786962a37e'
CHART_ARGS = ((640, 480), ['CHART EXACT SCALING 101', 'A  B  C  D'], [112, 219, 326, 433])
CHART_SHA256 = '1b9115113d049e050438d92260e66a2357bcce466ddb1619253f42b26eea66dd'

# Repeat calls are byte-identical and match the pinned known SHA-256.
ocr_first = mod.make_image(*OCR_ARGS)
ocr_second = mod.make_image(*OCR_ARGS)
require(ocr_first == ocr_second, 'OCR image bytes are not deterministic')
require(mod.sha256_bytes(ocr_first) == OCR_SHA256, 'OCR known SHA-256 differs')
chart_first = mod.make_image(*CHART_ARGS)
chart_second = mod.make_image(*CHART_ARGS)
require(chart_first == chart_second, 'chart image bytes are not deterministic')
require(mod.sha256_bytes(chart_first) == CHART_SHA256, 'chart known SHA-256 differs')

# Stored DEFLATE blocks are fixed across zlib versions and round-trip exactly.
sample = b'abc' * 30000
stored = mod.zlib_stored_blocks(sample)
require(stored[:2] == b'\x78\x01' and zlib.decompress(stored) == sample,
        'fixed stored-block zlib stream does not round-trip')

# Stdlib decode: geometry, fixed filter, border, glyphs, bars, background.
width, height, pixels = decode_png(ocr_first)
require((width, height) == (640, 360), 'OCR geometry')
require(pixel(pixels, width, 8, 8) == b'\x00\x00\x00', 'border corner must be black')
require(pixel(pixels, width, 34, 30) == b'\x00\x00\x00', 'first glyph pixel must be black')
require(pixel(pixels, width, 600, 300) == b'\xff\xff\xff', 'background must be white')
width, height, pixels = decode_png(chart_first)
require((width, height) == (640, 480), 'chart geometry')
require(pixel(pixels, width, 50, 400) == b'\x00\x00\x00', 'bar pixel must be black')
require(pixel(pixels, width, 50, 320) == b'\xff\xff\xff', 'above-bar pixel must be white')

# Unknown characters fail closed instead of falling back to a system font.
expect_failure(lambda: mod.make_image((640, 360), ['OCR EXACT SCALING \u00e9']), 'glyph')

# The producer no longer imports any imaging library.
source = (PROJECT / 'scripts' / 'prepare_exact_scaling_data.py').read_text(encoding='utf-8')
require('PIL' not in source and 'BytesIO' not in source and 'ImageFont' not in source,
        'producer still references PIL or BytesIO')
require('import zlib' in source and 'import struct' in source,
        'producer must use the stdlib PNG writer')
require('zlib.compress(' not in source, 'compressed output may vary by zlib version')

# Full preparation is repeat-deterministic and preserves counts, IDs, values,
# geometry, manifest schema, and zero overlap (read-only project data).
parent = mod.load_json(mod.PARENT_PATH)
first_payloads, first_overlap = mod.prepare_images(parent)
second_payloads, second_overlap = mod.prepare_images(parent)
require(first_payloads == second_payloads, 'prepare_images is not deterministic')
require(first_overlap == second_overlap, 'prepare_images overlap is not deterministic')
records = [json.loads(line) for line in
           first_payloads['eval/exact-scaling-calibration/images.jsonl'].decode('utf-8').splitlines()]
require(len(records) == 16, 'image record count')
require([row['index'] for row in records] == list(range(100, 116)), 'image indices')
require([row['id'] for row in records] == [f'exact-scaling-image-{i}' for i in range(100, 116)],
        'image IDs')
require(all(row['split'] == 'exact-scaling' for row in records), 'image split')
kinds = [row['kind'] for row in records]
require(kinds.count('ocr') == 8 and kinds.count('chart') == 8, 'ocr/chart split')
require(len({row['sha256'] for row in records}) == 16, 'image hashes not unique')
for row in records:
    payload = first_payloads[row['path']]
    require(mod.sha256_bytes(payload) == row['sha256'], f"image hash differs: {row['id']}")
    width, height, _pixels = decode_png(payload)
    require((width, height) == (row['width'], row['height']), f"geometry differs: {row['id']}")
    if row['kind'] == 'ocr':
        require((row['width'], row['height']) == (640, 360), 'OCR size')
        require(row['expected'] == row['code'] and row['code'].startswith('MG15-EXACT-'),
                'OCR code')
        require(set(row) == {'id', 'split', 'index', 'path', 'kind', 'expected', 'code',
                             'width', 'height', 'sha256'}, 'OCR record schema')
    else:
        require((row['width'], row['height']) == (640, 480), 'chart size')
        values = row['values']
        require(len(values) == 4 and all(value > 0 for value in values), 'chart values')
        require(row['expected'] == 'ABCD'[values.index(max(values))], 'chart expected')
        require(set(row) == {'id', 'split', 'index', 'path', 'kind', 'expected', 'values',
                             'width', 'height', 'sha256'}, 'chart record schema')
for side in first_overlap.values():
    require(all(value == 0 for value in side.values()), 'nonzero image overlap')

print(json.dumps({
    'status': 'PASS',
    'ocr_sha256': OCR_SHA256,
    'chart_sha256': CHART_SHA256,
    'repeat_deterministic': True,
    'known_sha_matches': True,
    'stdlib_png_decode': True,
    'fixed_stored_deflate_blocks': True,
    'no_pil_or_bytesio': True,
    'unknown_glyph_rejected': True,
    'prepare_images_deterministic': True,
    'image_records': len(records),
    'ocr_images': kinds.count('ocr'),
    'chart_images': kinds.count('chart'),
    'model_weights_loaded': False,
    'project_writes': 0,
}, sort_keys=True))
