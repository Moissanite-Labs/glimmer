import argparse
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument('--plan-sha256', required=True)
args = parser.parse_args()
PLAN_SHA = args.plan_sha256
path = ROOT / 'scripts' / 'prepare_exact_scaling_data.py'
spec = importlib.util.spec_from_file_location('prepare_plan_integrity', path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
result = mod.verify_plan_and_parents(mod.DEFAULT_PLAN, PLAN_SHA)
plan = result['plan']
mod.require(result['plan_sha256'] == PLAN_SHA, 'plan hash')
mod.require(result['script_files_verified'] == 3, 'script count')
mod.require(result['supporting_script_files_verified'] == 1, 'supporting count')
mod.require(result['model_integrity_files_verified'] == 4, 'model integrity count')
mod.require(result['runtime_dependency_files_verified'] >= 1900, 'runtime source count')
mod.require(result['siliquant_revision'] == plan['upstream_commits']['siliquant'], 'checkout revision')
mod.require(result['parent_data_files_verified_from_bytes'] == 68, 'parent data count')
mod.require(result['parent_heldout_files_verified_from_bytes'] == 29, 'held-out count')
mod.require(len(plan['parent_source_files']) == 440, 'source count')
mod.require(len(plan['evidence']) == 25, 'evidence count')
mod.require(not mod.EXPECTED_DATA_ROOT.exists(), 'data root created')
mod.require(not mod.DEFAULT_DATA_MANIFEST.exists(), 'data manifest created')
print(json.dumps({
    'status': 'PASS',
    'plan_sha256': PLAN_SHA,
    'script_files_verified': 3,
    'supporting_script_files_verified': 1,
    'model_integrity_files_verified': 4,
    'runtime_dependency_files_verified': result['runtime_dependency_files_verified'],
    'siliquant_checkout_revision': result['siliquant_revision'],
    'parent_source_files_verified': 440,
    'evidence_files_verified': 25,
    'parent_data_files_verified': 68,
    'parent_heldout_files_verified': 29,
    'data_root_created': False,
    'data_manifest_created': False,
    'project_writes': 0,
}, sort_keys=True))
