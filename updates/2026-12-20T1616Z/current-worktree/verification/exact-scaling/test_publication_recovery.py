import hashlib
import importlib.util
import json
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    'prepare_publication_recovery', PROJECT / 'scripts' / 'prepare_exact_scaling_data.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

MANIFEST = b'{"status":"test"}\n'
ROOT_REL = 'eval/exact-scaling-calibration'
MANIFEST_REL = 'prereg_exact_scaling_data_v2.json'


def expect_failure(operation, text):
    try:
        operation()
    except RuntimeError as error:
        mod.require(text in str(error), f'wrong failure: {error}')
        return
    raise RuntimeError(f'operation did not fail: {text}')


def payloads():
    return {
        f'{ROOT_REL}/file-{index:02d}.txt': f'payload-{index}\n'.encode()
        for index in range(36)
    }


def configure(root):
    mod.ROOT = root
    mod.EXPECTED_DATA_ROOT = root / ROOT_REL
    (root / 'eval').mkdir(parents=True)
    (root / 'receipts').mkdir()
    plan = root / 'plan.json'
    plan.write_bytes(b'plan\n')
    return plan, hashlib.sha256(plan.read_bytes()).hexdigest()


def staging_dirs(root):
    return sorted(path for path in (root / 'eval').glob(mod.STAGING_PREFIX + '*')
                  if path.is_dir())


def simulate_kill_between_renames(root, plan, plan_sha, manifest):
    """Simulate SIGKILL after the root rename but before the manifest link.

    SystemExit is not caught by the publisher's `except Exception`, and the
    finally clause preserves staging exactly in this window, which is the
    same state a real kill leaves behind.
    """
    original_link = mod.os.link

    def killed_link(source, destination):
        raise SystemExit('simulated SIGKILL between the two renames')

    mod.os.link = killed_link
    try:
        try:
            mod.publish_data(payloads(), MANIFEST, plan, plan_sha, manifest)
        except SystemExit:
            pass
        else:
            raise RuntimeError('simulated kill did not fire')
    finally:
        mod.os.link = original_link
    mod.require(mod.EXPECTED_DATA_ROOT.is_dir(), 'root rename must survive the kill')
    mod.require(not manifest.exists(), 'manifest must be missing after the kill')
    stale = staging_dirs(root)
    mod.require(len(stale) == 1 and (stale[0] / mod.JOURNAL_NAME).is_file(),
                'journal must survive the kill')
    return stale[0]


def build_staging_only(root, plan_sha, manifest_payload=MANIFEST, journal_plan_sha=None):
    """Construct the state a kill before the root rename leaves behind."""
    staging = root / 'eval' / (mod.STAGING_PREFIX + 'manual')
    for relative, payload in payloads().items():
        destination = staging / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
    (staging / MANIFEST_REL).write_bytes(manifest_payload)
    journal = mod.build_publish_journal(
        payloads(), manifest_payload,
        journal_plan_sha if journal_plan_sha is not None else plan_sha,
        ROOT_REL, MANIFEST_REL)
    (staging / mod.JOURNAL_NAME).write_bytes(mod.json_bytes(journal))
    return staging


with tempfile.TemporaryDirectory(prefix='publish-recovery-') as temporary:
    base = Path(temporary)

    # Case A: kill between the root rename and the manifest link. The next
    # call authenticates the journal and every final file hash, then
    # completes the manifest link instead of refusing.
    crash = base / 'crash-between'
    crash.mkdir()
    plan, plan_sha = configure(crash)
    manifest = crash / MANIFEST_REL
    simulate_kill_between_renames(crash, plan, plan_sha, manifest)
    result = mod.publish_data(payloads(), MANIFEST, plan, plan_sha, manifest)
    mod.require(result == 36, 'recovered publish count')
    mod.require(manifest.read_bytes() == MANIFEST, 'recovered manifest bytes')
    for relative, payload in payloads().items():
        mod.require((crash / relative).read_bytes() == payload,
                    f'recovered file differs: {relative}')
    mod.require(not staging_dirs(crash), 'staging not cleaned after recovery')

    # Case A2: kill after the manifest link but before staging cleanup. The
    # next call authenticates both published names and cleans the staging.
    post = base / 'crash-after-link'
    post.mkdir()
    plan, plan_sha = configure(post)
    manifest = post / MANIFEST_REL
    original_rmtree = mod.shutil.rmtree

    def killed_rmtree(*args, **kwargs):
        raise SystemExit('simulated SIGKILL during staging cleanup')

    mod.shutil.rmtree = killed_rmtree
    try:
        try:
            mod.publish_data(payloads(), MANIFEST, plan, plan_sha, manifest)
        except SystemExit:
            pass
        else:
            raise RuntimeError('simulated kill did not fire')
    finally:
        mod.shutil.rmtree = original_rmtree
    mod.require(mod.EXPECTED_DATA_ROOT.is_dir() and manifest.is_file(),
                'both names must survive the kill')
    mod.require(len(staging_dirs(post)) == 1, 'staging must survive the kill')
    result = mod.publish_data(payloads(), MANIFEST, plan, plan_sha, manifest)
    mod.require(result == 36, 'post-link recovery count')
    mod.require(manifest.read_bytes() == MANIFEST, 'post-link manifest bytes')
    mod.require(not staging_dirs(post), 'staging not cleaned after post-link recovery')

    # Case B: tampered final file after the kill. Recovery must fail closed
    # and leave every byte in place (no completion, no cleanup).
    corrupt = base / 'corrupt-final'
    corrupt.mkdir()
    plan, plan_sha = configure(corrupt)
    manifest = corrupt / MANIFEST_REL
    simulate_kill_between_renames(corrupt, plan, plan_sha, manifest)
    victim = corrupt / ROOT_REL / 'file-00.txt'
    victim.write_bytes(b'tampered\n')
    expect_failure(
        lambda: mod.publish_data(payloads(), MANIFEST, plan, plan_sha, manifest),
        'hash differs',
    )
    mod.require(not manifest.exists(), 'manifest must stay missing after failed recovery')
    mod.require(len(staging_dirs(corrupt)) == 1,
                'staging must not be cleaned without authentication')
    mod.require(victim.read_bytes() == b'tampered\n', 'tampered file must be left in place')
    mod.require(mod.EXPECTED_DATA_ROOT.is_dir(), 'root must be left in place')

    # Case B2: tampered staged manifest after the kill fails closed too.
    corrupt_manifest = base / 'corrupt-manifest'
    corrupt_manifest.mkdir()
    plan, plan_sha = configure(corrupt_manifest)
    manifest = corrupt_manifest / MANIFEST_REL
    stale = simulate_kill_between_renames(corrupt_manifest, plan, plan_sha, manifest)
    (stale / MANIFEST_REL).write_bytes(b'{"status":"tampered"}\n')
    expect_failure(
        lambda: mod.publish_data(payloads(), MANIFEST, plan, plan_sha, manifest),
        'staged manifest hash differs',
    )
    mod.require(not manifest.exists(), 'manifest must stay missing after failed recovery')
    mod.require(len(staging_dirs(corrupt_manifest)) == 1,
                'staging must not be cleaned without authentication')

    # Case C: kill before the root rename leaves staging only. The next call
    # authenticates the journal, rolls the staging back, and publishes fresh.
    pre = base / 'crash-before-rename'
    pre.mkdir()
    plan, plan_sha = configure(pre)
    manifest = pre / MANIFEST_REL
    build_staging_only(pre, plan_sha)
    mod.require(not mod.EXPECTED_DATA_ROOT.exists() and not manifest.exists(),
                'pre-rename kill must leave no final output')
    result = mod.publish_data(payloads(), MANIFEST, plan, plan_sha, manifest)
    mod.require(result == 36, 'publish after rollback count')
    mod.require(manifest.read_bytes() == MANIFEST, 'manifest after rollback publish')
    mod.require(not staging_dirs(pre), 'staging not rolled back')
    for relative, payload in payloads().items():
        mod.require((pre / relative).read_bytes() == payload,
                    f'file differs after rollback publish: {relative}')

    # Case D: a journal pinning a different plan hash fails closed and is
    # never cleaned up.
    wrong = base / 'wrong-plan'
    wrong.mkdir()
    plan, plan_sha = configure(wrong)
    manifest = wrong / MANIFEST_REL
    build_staging_only(wrong, plan_sha, journal_plan_sha='0' * 64)
    expect_failure(
        lambda: mod.publish_data(payloads(), MANIFEST, plan, plan_sha, manifest),
        'plan SHA-256',
    )
    mod.require(len(staging_dirs(wrong)) == 1,
                'staging must not be cleaned on plan hash mismatch')
    mod.require(not mod.EXPECTED_DATA_ROOT.exists() and not manifest.exists(),
                'no output may be produced on plan hash mismatch')

    # Case E: existing output without an authenticated staged journal is
    # never overwritten (exclusive no-overwrite behavior preserved).
    existing = base / 'existing'
    existing.mkdir()
    plan, plan_sha = configure(existing)
    manifest = existing / MANIFEST_REL
    mod.require(mod.publish_data(payloads(), MANIFEST, plan, plan_sha, manifest) == 36,
                'initial publish')
    expect_failure(
        lambda: mod.publish_data(payloads(), MANIFEST, plan, plan_sha, manifest),
        'without an authenticated staged journal',
    )
    mod.require(manifest.read_bytes() == MANIFEST, 'existing manifest must be untouched')
    for relative, payload in payloads().items():
        mod.require((existing / relative).read_bytes() == payload,
                    f'existing file must be untouched: {relative}')

print(json.dumps({
    'status': 'PASS',
    'crash_between_renames_recovered': True,
    'crash_after_link_cleaned': True,
    'tampered_final_file_fails_closed': True,
    'tampered_staged_manifest_fails_closed': True,
    'crash_before_rename_rolled_back': True,
    'wrong_plan_journal_fails_closed': True,
    'existing_output_never_overwritten': True,
    'atomicity_claimed': False,
    'model_weights_loaded': False,
    'project_writes': 0,
}, sort_keys=True))
