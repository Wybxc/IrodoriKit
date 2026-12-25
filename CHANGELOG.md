# Changelog

## 0.7.0

Finish pending jobs before upgrading. [Schema 2](Docs/Reference/RecordingJobs.md#versioning-and-recovery) rejects old plans so a resumed take cannot silently lose its voice. Keep completed WAVs or resubmit the original script with a new request ID. See the [upgrade guide](Docs/CLI/Installation.md#upgrade-from-060).

- **Breaking Swift API** — pass a single `SpeechRequest.voice` as `.description(text)`, `.recordings(names)` or `.embedding(name)`. The CLI, MCP and job inputs keep flat fields. Use `clear_voice` to suppress only a preset’s identity.
- Validate codec identity across checkpoints, decoder assets, history and reference features. A Fast-only codec directory selects Fast automatically. Reference duration defaults to 30 seconds when the checkpoint omits its limit.

- Use [Speaker Inversion or ordered recordings](Docs/Reference/Voices.md#choose-a-speaker-source) in v4.1 and v5. Reference limits now follow the checkpoint up to 120 seconds. The new cache key includes this limit.
- [Continue v5 speech](Docs/Reference/SpeechRequests.md#continue-a-recording) from a recording and its transcript. Swift callers can reuse the previous generated segment in memory.
- **Behavior change** — [long text](Docs/Reference/SpeechRequests.md#read-long-text) splits automatically on transcript or predicted duration overflow. Use `split: "single"` to force one pass. One take still produces one WAV.
- Finish outstanding jobs on their original runtime. Check `exclusive_inputs` for the expanded speaker controls and register voice assets when starting the service.

## 0.6.0

Finish pending jobs with their original runtime before upgrading. See the [upgrade guide](Docs/CLI/Installation.md#upgrade-from-050).

- Standard decoder workers check cancellation between windows. Stage 3 reports requested and assigned GPU shares, window counts and elapsed times per path. [Regression results](Docs/Performance/Decoder.md#decoder-regression-check) cover window changes and split boundaries.

- **Breaking** — `--models` now selects checkpoints only. [Decoder lookup](Docs/Models/Setup.md#where-the-commands-look) checks `--codec`, then the installation and then user assets. Select existing graphs explicitly. `prepare` uses `--output` for custom locations. The default reference encoder moved to `assets/reference`.
- Homebrew and full arm64 packages use a pinned [standard decoder](Docs/Models/Setup.md#get-the-standard-decoder). Swift callers can inspect local files with `DecoderAssets`. Official decoder identity follows version and verified file contents across moves.

- [Optimize the local 48 kHz decoder](Docs/Models/Setup.md#get-the-standard-decoder) for smaller ANE windows and polyphase convolutions. Optional `--gpu-decode` splits the final stage across devices. The default is zero. Keep the same graph folder and fraction for job recovery. Floating-point results can differ.

- **Breaking** — Swift exposes `engine.profile` and optional `report.profile`. CLI and MCP inventory entries use `profile`, and detailed replies use `assets.profile`. These replace flat model version, generator and step fields. Removed `supportsVoiceDesign` / `supports_voice_design`. Check [capabilities for each input](Docs/MCP/Reference.md#inventory-fields) and `exclusive_inputs` before rendering. Omit unsupported fields, including empty strings.
- Fix v4 forced splits that previously emitted unknown IDs for missing subwords.

- Support [v4.1 Small](Docs/Models/Setup.md#run-v41-small) RF, MF, PDD4 and PDD2 across Swift, CLI, recording jobs and MCP. Use upstream weights directly or run in FP16.
- Use [v4 captions and emoji](Docs/MCP/Delivery.md#irodori-tts-v4) with optional reference audio. Inspect the selected model for its delivery guide and supported controls.
- Unlabelled model directories now use revision `local`, including folders named `fp16` or `fp32`. Set [explicit labels](Docs/Models/CustomModels.md#label-custom-assets-for-jobs) to match existing job records.

## 0.5.0

- Inspect model conditioning support before loading weights with Swift `options.inspect().capabilities` or MCP `irodori_info` for a selected model. MeanFlow rejects a voice description inherited from a speaker just like an explicit one.
- Recording jobs report unsupported conditioning as `invalid_item` and keep rendering valid takes. [Technical retries](Docs/Reference/RecordingJobs.md#retry-or-record-a-pickup) skip errors marked nonretryable. Submit corrected lines as pickups.

- Jobs report the [sampling strategy](Docs/Internals/Scheduling.md#what-survives-a-restart) and per-clip execution counts. Long conditioning sequences can trigger independent sampling. Grouped recovery can change the output of a pending take even at a fixed seed.
- The standard RF pipeline can sample two compatible lines together. Set [`--micro-batch 1`](Docs/Internals/Scheduling.md#which-lines-share-a-tensor) to keep per-line sampling. MLX kernel fusion and Core ML window selection can change samples at a fixed seed.
- [Run v5 Small PDD4, PDD2 and MeanFlow](Docs/Models/Setup.md#run-a-distilled-model) with either decoder. The engine, CLI and MCP report the detected generator and step count. MeanFlow rejects Voice Design and accepts style and reference audio.
- Check [LoRA transfer results](Docs/Performance/Distilled.md#voice-transfer) before switching generators in a production script.

### Upgrade from 0.4.0

Finish queued jobs and retries with their original runtime, including jobs started on 0.5.0-dev. Schema 1 recordings remain readable. Restart shared services and MCP clients together. Keep the same checkpoints and decoder directories.

## 0.4.0

- [Register a local checkpoint](Docs/MCP/Models.md) while another client records. Use `irodori_register_model`, the connected CLI's `register-model` or [Swift](Docs/Swift/RecordingJobs.md#use-multiple-checkpoints). Choose a model per line, batch or job. One shared engine loads weights on demand. An optional display label helps distinguish checkpoints.
- [Direct v5 dialogue and wordless sounds](Docs/MCP/Delivery.md) with guidance returned for the selected model. Loading or switching weights leaves the MCP tool list unchanged. This release supports Irodori-TTS v5 Small RF.
- [Recover a lost receipt](Docs/Reference/RecordingJobs.md#submit-once-and-reconnect) with the original request even if inference assets are missing. Changed input still conflicts. New job plans record checkpoint metadata to catch replacements during loading or recovery.
- Inspect an in-progress export under `--models` again after writing finishes. Discovery and inspection leave the file free to change until first use. Detailed inspection rechecks external files such as the tokenizer.

### Upgrade from 0.3.x

- **CLI and server flags changed.** Use `--model ID=PATH`, `--models DIR` and `--model-id ID`. The `--precision` flag is removed. `--dtype` still sets runtime precision. See the [migration table](Docs/CLI/Installation.md#upgrade-from-031).
- **Inventory responses changed.** `irodori info`, `irodori_info({})` and Swift `service.info()` now separate the model catalog and shared service state. [Request a specific model](Docs/MCP/Reference.md#inventory-fields) for assets, precision and delivery guidance in MCP.
- Keep your local models and completed recordings. Finish pending jobs and retries on their original runtime. The [job format](Docs/Reference/RecordingJobs.md#versioning-and-recovery) stays at schema 1.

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
