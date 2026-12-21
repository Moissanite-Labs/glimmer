# Archived experimental H200 Run 4

The receipt and cathedral manifest are original Hub bytes. The full 36-entry
`SHA256SUMS` is retained for verifying a complete download. Its 34 omitted
files consist of 17 weight shards and 17 supporting files. The pinned Hub
location, omitted hashes and original gate-script hashes are in
`archive_manifest.json`. The git copy contains no weights.

From the repository root, run
`python3 -I -B scripts/verify_cathedral_archive.py` with full git history.
This checks the two present Hub files, the partition of the original inventory,
and the four original gate scripts from the receipt's source commit.
Alternatively, from this directory run `sha256sum -c SHA256SUMS.repo`.
The external files require a separate download for byte verification.

Run 4 used unequal control search and refinement. Its preserved aggregates
describe whole pipelines. Matched control results are still unmeasured.
