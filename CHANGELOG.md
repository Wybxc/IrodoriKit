# Changelog

## 0.2.0

First packaged release for macOS arm64.

### Speech

- Run the original FP32 or converted FP16 Irodori v5 Small 40-step model with MLX and the standard 48 kHz or fast 24 kHz Core ML decoder.
- Choose voice and style captions, registered references or plain PEFT LoRA adapters. Optionally reuse encoded reference features across processes.
- Let the runtime schedule batches automatically or request serial or pipeline execution. Compare [measured latency and energy](Docs/Performance.md).

### Recording and integration

- Use `IrodoriKit` for individual waveforms or ordered batches and `IrodoriJobs` for persistent recording rounds. Both are public Swift products.
- Use CLI commands or six MCP tools over private stdio or a shared same-user Unix socket. Follow partial results, cancel pending work, retry failures, record pickups and resolve editorial selections.
- Inspect local checkpoint metadata with `irodori info`. Set `IRODORI_HOME` to work outside the checkout.

### Moving from development snapshots

- [Job schema 1](Docs/Jobs.md#versioning-and-recovery) includes runtime and asset revisions and the identities of used adapters and recordings. Existing unversioned records remain readable with their original compatibility checks.
- Use [standard Xcode commands](CONTRIBUTING.md) for building and testing. Follow [local asset setup](Docs/GettingStarted.md) with an external client. Existing prepared model directories can be reused.
- The binary archive includes both commands, Metal resources and third-party notices. It is ad hoc signed without Apple notarization. Core ML placement of the fast decoder remains unconfirmed.
