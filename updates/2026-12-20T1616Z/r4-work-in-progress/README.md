# R4 work in progress - do not run

`verify_exact_scaling_arm_selection.py` here is the exact post-r3-review working copy at SHA-256 `9e4495fec478540d0dad87f503e0651f440c29499004dc525773be59ba2145ee`.

At snapshot time it contained partial changes for six-package runtime pins, exact import origins, empty bytecode-cache isolation, named receipt paths, and same-byte JSON parsing. The producer, independent verifier, plan builder, receipt custody, fresh compare execution, and tests had not been updated to match. The r3 plan therefore does not pin this file and no post-edit test result is claimed.

The other current files are in `../current-worktree/`. The exact earlier r3 arm runner is in `../r3-static-evidence/scripts/` for hash comparison only, not execution approval.
