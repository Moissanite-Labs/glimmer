# Reference copy verification, 2026-12-20

The first temporary sili-vertical copies contained a download-status line added by the retrieval tool. Those copies were not treated as raw source. Fresh files were fetched through the GitHub API and the wrapper files were replaced.

The fresh copies match the declared Git blob SHA-1 values:
- `src/sili_vertical/v5_hf_packer.py`: `de316c9a3abf9730b5f237a048c2f384bcfe2b73`.
- `src/sili_vertical/codecs_ref.py`: `96e089845cb2baacd75a4d3a01049599967f92e2`.
- `src/sili_vertical/native_bridge.py`: `af04f5b8f00e370225ac5c71193532363c2b8ea0`.
- `src/sili_vertical/slqw4_native_runtime.py`: `c5948d5d50c6284b889c929a35cde5c6508454dd`.

`siliquant/codecs/gauges.py` was copied from the clean local main checkout at `016bb3bc4645019b4ada8e19ed3ce3a0ec8b88ef`. Its Git blob SHA-1 is `eb062032399608b6d69771b7ef22f6503950c1af` and its SHA-256 is `1273d15d50755454cc00f1725a15a46ccb10e9351edcf2f5ffd98c4812b3142d`.

The online-FWHT files match the PR173 export manifest. `modeling_qwen4_fwht.py` has SHA-256 `098652e0fce22db3256ebcd0510fbc12ebf10c43ccbe31b7487122383ceeb701`. `encoding_qwen4.py` has SHA-256 `65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7`.

`reference/PINNED_SOURCES.json` records the current main heads, source URLs, byte counts, Git blob SHA-1 values, and SHA-256 values for all 27 reference files.
