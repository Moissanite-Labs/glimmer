# Publishing checks

The following new documents passed both prose checks with exit code 0: `README.md`, `HANDOFF_3080_8GB.md`, `CAPABILITY_LEDGER.md`, `analyses/exact-scaling-plan-blocker-2026-12-20.md`, `analyses/team-handoff-target-2026-12-20.md`, and `analyses/reference-copy-verification-2026-12-20.md`.

```bash
python3 ~/.hermes/team-skills/scripts/check-prose.py README.md HANDOFF_3080_8GB.md CAPABILITY_LEDGER.md analyses/exact-scaling-plan-blocker-2026-12-20.md analyses/team-handoff-target-2026-12-20.md analyses/reference-copy-verification-2026-12-20.md
python3 ~/.hermes/team-skills/scripts/check-prose.py --dupes README.md HANDOFF_3080_8GB.md CAPABILITY_LEDGER.md analyses/exact-scaling-plan-blocker-2026-12-20.md analyses/team-handoff-target-2026-12-20.md analyses/reference-copy-verification-2026-12-20.md
```

Older notes are preserved as raw historical evidence under the owner's explicit raw-handoff instruction. They are not presented as newly edited prose.

A separate read-back checked all 287 payload paths and copied hashes, Python AST, JSON, residual paths, exact token formats, private keys, CRLF, and oversize files. It found no issues. Two initial token warnings were ordinary identifiers, not credentials. The earliest hashes of all 27 reference files match their source pins.
