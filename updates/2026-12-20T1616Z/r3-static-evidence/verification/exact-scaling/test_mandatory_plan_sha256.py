import json
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
VERIFIER = PROJECT / 'verification' / 'verify_exact_scaling_prereg.py'
REQUIRED_MESSAGE = '--plan-sha256 is required for plan, data, and compare modes'


def run(*args):
    return subprocess.run(
        [sys.executable, str(VERIFIER), *args],
        capture_output=True, text=True, cwd=PROJECT, timeout=300,
    )


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


results = {}
for label, mode_args in (
    ('plan', ['--mode', 'plan']),
    ('data', ['--mode', 'data']),
    ('auto', ['--mode', 'auto']),
    ('default', []),
    ('compare', ['--mode', 'compare', '--compare', 'r1.json', 'r2.json', 'r3.json']),
):
    completed = run(*mode_args)
    require(completed.returncode == 1,
            f'{label} mode without --plan-sha256 must exit 1, got {completed.returncode}')
    require(REQUIRED_MESSAGE in completed.stderr,
            f'{label} mode missing the required-argument error: {completed.stderr}')
    require('PASS' not in completed.stdout,
            f'{label} mode produced output without --plan-sha256')
    results[label] = 'rejected'

# Self-test may omit --plan-sha256 and must still pass.
completed = run('--mode', 'self-test')
require(completed.returncode == 0, f'self-test without sha failed: {completed.stderr}')
measurement = json.loads(completed.stdout)
require(measurement['status'] == 'PASS' and measurement['mode'] == 'self-test',
        'self-test measurement')
results['self-test'] = 'accepted_without_sha'

# Self-test also accepts an explicitly provided hash.
completed = run('--mode', 'self-test', '--plan-sha256', '0' * 64)
require(completed.returncode == 0, f'self-test with sha failed: {completed.stderr}')
results['self-test_with_sha'] = 'accepted'

print(json.dumps({
    'status': 'PASS',
    'modes_requiring_plan_sha256': results,
    'project_writes': 0,
}, sort_keys=True))
