"""Verify the local Run 4 evidence against the complete original Hub inventory."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "receipts/h200-run4-cathedral-7d1bfe96fc"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inventory(path):
    entries = {}
    for line in path.read_text().splitlines():
        sha, name = line.split()
        require(name == Path(name).name and name not in entries, "invalid inventory name")
        require(len(sha) == 64 and all(c in "0123456789abcdef" for c in sha), "invalid SHA-256")
        entries[name] = sha
    return entries


def verify(root=ARCHIVE):
    full = inventory(root / "SHA256SUMS")
    present = inventory(root / "SHA256SUMS.repo")
    metadata = json.loads((root / "archive_manifest.json").read_text())
    omitted = {name: row["sha256"] for name, row in metadata["omitted_files"].items()}
    require(len(full) == 36 and len(omitted) == 34 and len(present) == 2, "inventory counts")
    require(not present.keys() & omitted.keys() and present | omitted == full, "inventory partition")
    for name, sha in present.items():
        require(hashlib.sha256((root / name).read_bytes()).hexdigest() == sha, f"hash mismatch: {name}")
    manifest = json.loads((root / "cathedral_manifest.json").read_text())
    require(manifest["shards"] == {n: h for n, h in omitted.items() if n.endswith(".safetensors")},
            "shard inventory mismatch")
    receipt = json.loads((root / "receipt.json").read_text())
    require(receipt["file_sha256"] == {n: h for n, h in full.items()
                                        if n not in ("receipt.json", "verification.json")},
            "receipt hash inventory mismatch")
    require(receipt["source_commit"] == metadata["source_commit"], "source commit mismatch")
    scripts = metadata["gate_script_sha256"]
    require(set(scripts) == {f"scripts/{name}.py" for name in
            ("evaluate_cathedral", "stage_cathedral", "vision_smoke", "hub_check")}, "gate script inventory")
    for name, sha in scripts.items():
        historical = subprocess.check_output(
            ["git", "show", f'{metadata["source_commit"]}:{name}'], cwd=ROOT)
        require(hashlib.sha256(historical).hexdigest() == sha, f"gate script mismatch: {name}")
    print(f"Verified {len(present)} present Hub files, {len(omitted)} omitted entries "
          f"({len(manifest['shards'])} weight shards), {len(scripts)} historical gate scripts.")


if __name__ == "__main__":
    verify()
