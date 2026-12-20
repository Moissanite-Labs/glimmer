# Exact-scaling plan draft status, 2026-12-20

The planning child stopped after creating one unreviewed draft: `scripts/prepare_exact_scaling_data.py`, SHA-256 `f81bb49d8bb7ae8f118d414b64e02ab676413cf51ed18347b45e6c76d823d1bf`.

The draft conflict was between verifying every parent file hash and a literal instruction not to read held-out data. Hash verification reads bytes. Model evaluation reads and executes the contents as inputs. These are different operations.

Lead ruling for the continued plan: hash-only integrity reads of parent held-out files are allowed. Parsing held-out prompts as model inputs, running them through a model, or using their outputs for arm selection is forbidden until the registered final quality evaluation. The independent verifier must record this distinction.

No calibration data was generated. No model outputs were run. The other three plan files did not exist at the time of this note. Nothing was committed by the planning child.
