# Receipt versions

The existing `plain-vision.request.json`, `plain-vision.response.json` and
`baseline-summary.json` are historical baseline v1 artifacts from the older
vision prompt and 64-token generation path. They do not represent the current
12-case GGUF OCR protocol (512-token cap) or the separate H200 assistant
recipient prefill. New GGUF summaries use schema v2. Their original
bytes are retained. The historical coding responses also predate the current
cap sweep. That sweep measures cap selection on the same coding prompt.

The H200 Run 4 archive has its own experimental protocol and receipt metadata.
See [the archive](h200-run4-cathedral-7d1bfe96fc/README.md).
