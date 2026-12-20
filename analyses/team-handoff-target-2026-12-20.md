# Team handoff target and scope, 2026-12-20

Target: https://github.com/Moissanite-Labs/siliglimmer

The owner asked for all raw project work to be placed there for team analysis, including logs, preregistrations, results, and analyses. The team will start runs on NVIDIA 3080 hardware with 8 GiB VRAM. The owner then clarified that the repo is empty and asked for raw work now, with structure later.

Scope used for this raw push:
- Include source scripts, preregistrations, receipts, gitignored logs, eval inputs, independent evidence, scratch analyses, the owner runbook, and pinned public reference texts and code.
- Do not upload the 95.144 GiB of model files or the 9.872 GiB of quant artifacts and Hessian caches to GitHub. Record their sizes, model revisions, existing verification receipts, and regeneration paths instead.
- Do not copy the clean nested llama.cpp or siliquant clones. Record their HEAD pins and use the root scripts and reference copies for the project-specific work.
- Redact local home and temporary paths and any common token patterns before publication. Preserve original SHA-256 values in the handoff manifest.
- Push raw work directly to main as authorized by the owner. No model checkpoint, paid cloud run, or fine-tuning run is included or authorized by this handoff.
