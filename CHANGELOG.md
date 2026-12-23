# Changelog

## Unreleased

- [Register a local checkpoint](Docs/MCP/Models.md) with `irodori_register_model` or `irodori register-model` while another client records. Pass a `path` with optional `revision` and `label`. Each request chooses its own model. One shared engine loads weights on demand.
- **Preview change.** Registration replaces `irodori_load_model`. Use listed IDs directly. `irodori_info({})` returns `default_model_id`, `models` and `service`. Pass `model_id` for assets and delivery guidance. [See the new response shapes](Docs/MCP/Reference.md#inventory-fields).
- [Recover a lost receipt](Docs/Reference/RecordingJobs.md#submit-once-and-reconnect) using the original input even when inference assets are missing. A changed request still conflicts. A replacement checkpoint detected during engine loading leaves the affected job recoverable.
- Inspect an in-progress export under `--models` again after writing finishes. Discovery and inspection leave the file free to change until first use. Detailed inspection rechecks external files such as the tokenizer.
- The commands identify this preview as `0.4.0-dev+3`. Recording jobs keep their `0.4.0-dev` runtime identity.
- [Direct expressive dialogue and wordless sounds](Docs/MCP/Delivery.md) with version-specific guidance. The tool list stays fixed. Only v5 Small RF is supported.
- **Breaking CLI change.** Register `--model ID=PATH`, discover child folders with `--models DIR` and select one with `--model-id ID`. `--precision` is removed. `--dtype` still sets runtime precision. See the [migration table](Docs/CLI/Installation.md#multi-model-preview).
- [Swift services](Docs/Swift/RecordingJobs.md#use-multiple-checkpoints) can register checkpoints and bind requests to a model. Short results and job receipts include the resolved ID and revision. New schema 1 plans record checkpoint metadata to catch file replacements at dispatch and recovery. Finish older runtime-bound jobs with their original commands.

## 0.3.1

- Start with a [Terminal, MCP or Swift guide](Docs/README.md). Shared references describe models, speech, voices and recording jobs. The performance overview distinguishes first-clip latency from batch throughput.
- The MCP initialization response includes tool selection, cursor and retry guidance for agents. Existing tools and their arguments are unchanged.
- When assets are missing, `irodori doctor` links directly to [model setup](Docs/Models/Setup.md). The archive links to the [documentation index](Docs/README.md). The old shared getting-started page has been retired.
- [Upgrade from 0.3.0](Docs/CLI/Installation.md#upgrade-from-030) using the same local assets. Complete pending jobs on their original runtime. This release keeps job schema 1.

## 0.3.0

### Installation and upgrade

- The CLI and MCP server now use `~/Library/Application Support/IrodoriKit` by default. To reuse the previous working-directory layout, set `IRODORI_HOME` to its absolute path. [Upgrade instructions](Docs/CLI/Installation.md#upgrade-from-02) cover model files and pending jobs.
- Prepare local decoder and reference graphs with `irodori prepare decoder` and `irodori prepare encoder`. Both also load directly from compatible upstream snapshots. No model files ship with the commands.
- Use `irodori doctor` to check local setup. `irodori info` adds resolved paths for local clients and separates storage precision from runtime precision.
- Play a line with `irodori speak --play` or export a named WAV with `--out FILE.wav`, including through a shared session.

### Upstream models and integrations

- `--model` accepts a directory or an individual upstream safetensors export. The tokenizer can be shared across checkpoints or selected with `--tokenizer`.
- `--dtype fp16` and `--dtype fp32` cast weights in memory. `--precision` continues to select a subdirectory. Swift callers can set `EngineOptions.dtype` and `EngineOptions.tokenizer`.
- Support compatible single-slot PEFT exports and wrapped saved duration heads. Reject incompatible MF and multi-head PDD generators in inspection and at load.
- Job schema 1 adds optional `storage_precision` to the saved configuration. `precision` describes runtime weights. Finish existing version-bound jobs on their original runtime.

## 0.2.0

First packaged release for macOS arm64.

### Speech

- Run the original FP32 or converted FP16 Irodori v5 Small 40-step model with MLX and the standard 48 kHz or fast 24 kHz Core ML decoder.
- Choose voice and style captions, registered references or plain PEFT LoRA adapters. Optionally reuse encoded reference features across processes.
- Let the runtime schedule batches automatically or request serial or pipeline execution. Compare [measured latency and energy](Docs/Performance/README.md).

### Recording and integration

- Use `IrodoriKit` for individual waveforms or ordered batches and `IrodoriJobs` for persistent recording rounds. Both are public Swift products.
- Use CLI commands or six MCP tools over private stdio or a shared same-user Unix socket. Follow partial results, cancel pending work, retry failures, record pickups and resolve editorial selections.
- Inspect local checkpoint metadata with `irodori info`. Set `IRODORI_HOME` to work outside the checkout.

### Moving from development snapshots

- [Job schema 1](Docs/Reference/RecordingJobs.md#versioning-and-recovery) includes runtime and asset revisions and the identities of used adapters and recordings. Existing unversioned records remain readable with their original compatibility checks.
- Use [standard Xcode commands](CONTRIBUTING.md) for building and testing. Follow [local asset setup](Docs/Models/Setup.md) with an external client. Existing prepared model directories can be reused.
- The binary archive includes both commands, Metal resources and third-party notices. It is ad hoc signed without Apple notarization. Core ML placement of the fast decoder remains unconfirmed.
