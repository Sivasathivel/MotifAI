# Provider fixtures (T-PRV-01)

Each file is the body of a provider reply, in the shape the provider's public API reference documents.
Status of every fixture is in `STATUS.json`: `documented` (written from the reference, not recorded) or
`recorded` (captured from the real service by `python -m motif_ai.core.providers.record`).  A fixture
stays `documented` until it has been recorded; the contract tests report which ones still are.
