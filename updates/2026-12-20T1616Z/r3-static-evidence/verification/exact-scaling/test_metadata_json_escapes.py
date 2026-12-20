import importlib.util
import json
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


P = load('prepare_metadata_escapes', PROJECT / 'scripts' / 'prepare_exact_scaling_data.py')
V = load('verifier_metadata_escapes', PROJECT / 'verification' / 'verify_exact_scaling_prereg.py')


def expect_failure(operation, text, module=P):
    try:
        operation()
    except RuntimeError as error:
        module.require(text in str(error), f'wrong failure: {error}')
        return
    raise RuntimeError(f'operation did not fail: {text}')


with tempfile.TemporaryDirectory(prefix='metadata-escapes-') as temporary:
    root = Path(temporary)

    # An escaped held-out name must decode to the exact string token and
    # collide with the fresh tool name, so disjointness rejects it.
    colliding = root / 'colliding_tool.jsonl'
    colliding.write_text(
        '{"id": "held-tool-00", "messages": [{"content": "secret prompt"}], '
        '"tools": [{"function": {"name": "synthetic\\u005farchive_weather"}}]}\n',
        encoding='utf-8',
    )
    producer_rows = P.load_tool_metadata(colliding)
    verifier_rows = V.tool_metadata_only(colliding)
    expected_rows = [{'id': 'held-tool-00', 'tool_names': ['synthetic_archive_weather']}]
    P.require(producer_rows == expected_rows, 'producer did not decode the escaped name')
    P.require(verifier_rows == expected_rows, 'verifier did not decode the escaped name')
    fresh_names = P.function_names([P.make_fresh_trace(index) for index in range(100, 116)])
    P.require(fresh_names == {'synthetic_archive_weather'}, 'fresh tool names differ')
    held_names = {name for row in producer_rows for name in row['tool_names']}
    expect_failure(
        lambda: P.require(fresh_names.isdisjoint(held_names),
                          'fresh and held-out tool function names are not disjoint'),
        'not disjoint',
    )
    verifier_held_names = {name for row in verifier_rows for name in row['tool_names']}
    expect_failure(
        lambda: V.require(fresh_names.isdisjoint(verifier_held_names),
                          'fresh and held-out tool function names are not disjoint'),
        'not disjoint',
        module=V,
    )

    # Escaped id/path decode exactly; key-like text inside string values is
    # never parsed as metadata.
    escaped_image = root / 'escaped_image.jsonl'
    escaped_image.write_text(
        '{"expected": "secret", "id": "held\\u002dimage\\u002d00", '
        '"path": "eval\\/data\\/heldout\\/images\\/held-00-text.png"}\n',
        encoding='utf-8',
    )
    expected_image = [{'id': 'held-image-00',
                       'path': 'eval/data/heldout/images/held-00-text.png'}]
    P.require(P.load_image_metadata(escaped_image) == expected_image,
              'producer did not decode escaped image metadata')
    P.require(V.image_metadata_only(escaped_image) == expected_image,
              'verifier did not decode escaped image metadata')

    decoy = root / 'decoy.jsonl'
    decoy.write_text(
        '{"id": "image-0", "path": "images/0.png", '
        '"expected": "text mentioning \\"path\\": \\"evil.png\\" and '
        '\\"id\\": \\"fake\\" inside a string"}\n',
        encoding='utf-8',
    )
    decoy_expected = [{'id': 'image-0', 'path': 'images/0.png'}]
    P.require(P.load_image_metadata(decoy) == decoy_expected,
              'producer parsed key-like text inside a string value')
    P.require(V.image_metadata_only(decoy) == decoy_expected,
              'verifier parsed key-like text inside a string value')

    # Nested tool_call ids are not the singleton top-level id.
    nested = root / 'nested.jsonl'
    nested.write_text(
        '{"id": "held-tool-00", "messages": [{"tool_calls": [{"id": "call-held-tool-00",'
        ' "function": {"name": "synthetic_weather"}}]}], "tools": []}\n',
        encoding='utf-8',
    )
    P.require(P.load_tool_metadata(nested) == [
        {'id': 'held-tool-00', 'tool_names': ['synthetic_weather']}
    ], 'producer collected a nested id as the singleton')
    P.require(V.tool_metadata_only(nested) == [
        {'id': 'held-tool-00', 'tool_names': ['synthetic_weather']}
    ], 'verifier collected a nested id as the singleton')

    # Malformed escapes, non-string singletons, and duplicate singleton
    # id/path fields are rejected by both independent readers.
    malformed = root / 'malformed.jsonl'
    malformed.write_text(
        '{"id": "image-0", "path": "images/0.png", "note": "bad\\u00zz"}\n',
        encoding='utf-8',
    )
    expect_failure(lambda: P.load_image_metadata(malformed), 'malformed')
    expect_failure(lambda: V.image_metadata_only(malformed), 'malformed', module=V)

    nonstring = root / 'nonstring.jsonl'
    nonstring.write_text('{"id": 7, "path": "images/0.png"}\n', encoding='utf-8')
    expect_failure(lambda: P.load_image_metadata(nonstring), 'not a JSON string')
    expect_failure(lambda: V.image_metadata_only(nonstring), 'not a string', module=V)

    duplicate_id = root / 'duplicate_id.jsonl'
    duplicate_id.write_text(
        '{"id": "image-0", "id": "image-1", "path": "images/0.png"}\n',
        encoding='utf-8',
    )
    expect_failure(lambda: P.load_image_metadata(duplicate_id), 'exactly one top-level id')
    expect_failure(lambda: V.image_metadata_only(duplicate_id),
                   'exactly one top-level image id', module=V)

    duplicate_path = root / 'duplicate_path.jsonl'
    duplicate_path.write_text(
        '{"id": "image-0", "path": "images/0.png", "path": "images/1.png"}\n',
        encoding='utf-8',
    )
    expect_failure(lambda: P.load_image_metadata(duplicate_path), 'exactly one top-level path')
    expect_failure(lambda: V.image_metadata_only(duplicate_path),
                   'exactly one top-level image path', module=V)

    duplicate_tool_id = root / 'duplicate_tool_id.jsonl'
    duplicate_tool_id.write_text(
        '{"id": "held-tool-00", "id": "held-tool-01", '
        '"tools": [{"function": {"name": "synthetic_weather"}}]}\n',
        encoding='utf-8',
    )
    expect_failure(lambda: P.load_tool_metadata(duplicate_tool_id), 'exactly one top-level id')
    expect_failure(lambda: V.tool_metadata_only(duplicate_tool_id),
                   'exactly one top-level tool id', module=V)

    nonstring_name = root / 'nonstring_name.jsonl'
    nonstring_name.write_text(
        '{"id": "held-tool-00", "tools": [{"function": {"name": 7}}]}\n',
        encoding='utf-8',
    )
    expect_failure(lambda: P.load_tool_metadata(nonstring_name), 'not a JSON string')
    expect_failure(lambda: V.tool_metadata_only(nonstring_name), 'not a string', module=V)

# Producer and verifier readers agree on the real held-out metadata (read-only).
held = PROJECT / 'eval' / 'data' / 'heldout'
P.require(P.load_tool_metadata(held / 'tool_traces.jsonl')
          == V.tool_metadata_only(held / 'tool_traces.jsonl'),
          'producer and verifier tool metadata readers disagree')
P.require(P.load_image_metadata(held / 'images.jsonl')
          == V.image_metadata_only(held / 'images.jsonl'),
          'producer and verifier image metadata readers disagree')

print(json.dumps({
    'status': 'PASS',
    'escaped_name_decoded': 'synthetic_archive_weather',
    'escaped_name_collision_rejected': True,
    'escaped_id_path_decoded': True,
    'string_interior_keys_not_parsed': True,
    'nested_id_not_singleton': True,
    'malformed_escape_rejected': True,
    'nonstring_singleton_rejected': True,
    'duplicate_singleton_rejected': True,
    'producer_verifier_readers_agree_on_heldout': True,
    'model_weights_loaded': False,
    'project_writes': 0,
}, sort_keys=True))
