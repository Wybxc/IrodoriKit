# Architecture and design decisions

IrodoriKit is a single Swift package for Irodori v5 Small on Apple Silicon. A desktop app can use the same inference and production APIs as the two commands.

```mermaid
flowchart TB
    App[Swift application] --> Core[IrodoriKit]
    App --> Jobs[IrodoriJobs]
    CLI[irodori] --> Jobs
    CLI -->|optional local socket| MCP[irodori-mcp]
    Agent[Agent] -->|stdio| MCP
    MCP --> Jobs
    Jobs --> Core
    Jobs --> Store[(Local job files)]
    Core --> F[Frontend]
    F --> S[Sampler]
    S --> D[Decoder]
```

## Runtime boundary

[IrodoriKit](../Sources/IrodoriKit) accepts local model paths and `SpeechRequest` values. A request contains the actual spoken text, optional caller ID, voice conditions, seed and duration. It returns `Speech` with samples, normalized text and timing data. It knows nothing about scripts, take numbers, job directories, sockets or MCP sessions.

The original v5 Small checkpoint and its FP16 conversion keep the 40-step flow sampler and caption controls. That makes it possible to compare against the original MLX port with the same sampling workload and to apply compatible PEFT adapters. Distilled models have different sampling requirements. See the [comparison](Comparison.md).

### Loading local assets

The command layer resolves the data directory and passes explicit URLs to the libraries. Model acquisition stays with an external client. This keeps inference offline and allows an application to reuse existing assets. The [checkpoint loader](../Sources/IrodoriKit/Model/Checkpoint.swift) normalizes upstream and MLX parameter names, reads embedded configuration or a sidecar and applies any requested floating-point cast before installing parameters. The original on-disk checkpoint is never rewritten.

The [codec layout](../Sources/IrodoriKit/Codec/CodecAssets.swift) is shared by inspection, local preparation and decoding. The pinned upstream snapshot omits a duplicate set of stage 2 weights. Preparation copies the selected graphs to a new directory. Direct loading builds the wide graph in temporary storage only on demand. The paths produce the same inputs to Core ML.

### Inference stages

The [engine](../Sources/IrodoriKit/Engine.swift) separates state by stage.

| Actor | State it owns | Reason |
|---|---|---|
| Frontend | Tokenizer, optional CPU reference encoder and reference features | Prepare the next line without accessing mutable MLX tensors |
| Sampler | MLX model, original parameter handles and active LoRA | Serialize weight changes with generation. Keep array creation, use and synchronization on the sampler side |
| Decoder | Reusable Core ML graphs, window state and inverse FFT resources | Decode the previous completed sample while the GPU works on its successor |

MLX handles conditioning and sampling on the GPU. Core ML runs the DACVAE graphs with CPU or CPU/Neural Engine preferences. Core ML decides actual device placement. The transfer between stages is a contiguous array of 32 Float values per latent frame, plus small host metadata. Only complete utterances reach the callback. There is no pure MLX decoder path or per-operator device routing.

The sampler constructs LoRA changes from retained base parameters and restores affected keys before using the next voice. Normalized reference codec features can be reused across adapters. Speaker conditioning is evaluated with the current weights. See [voice identities and caching](Models.md#reuse-and-identity).

## Scheduling

A batch is a sequence of independent utterances. Durations, captions and adapters can all vary. A padded tensor batch would tie the work to the longest utterance and complicate switching weights. The bounded pipeline uses one item of lookahead and one previous latent.

```text
                first          steady state                  drain
Frontend        prepare 0      prepare i+1
Sampler                        sample i
Decoder                        decode i-1 and emit           last clip
```

For `auto`, one utterance runs serially. Two or more with the standard 48 kHz decoder use the pipeline. The fast 24 kHz decoder stays serial. Explicit `serial` and `pipeline` override the policy. The [measurements](Performance.md) show the latency and throughput tradeoffs. A pipeline exposes an opportunity for overlap. Its correctness contract is ordered delivery, independent voices and equivalent audio. Actual overlap is measured in the [benchmark](../Benchmarks/README.md).

The actors protect their own mutable state between calls. The bound applies to an individual batch and the sink applies backpressure. Direct callers can interleave. See the [Swift contract](Swift.md#concurrency-and-failure) for cancellation and errors.

## Production boundary

[IrodoriJobs](../Sources/IrodoriJobs) owns speakers, lines, takes, alias resolution, queueing, checkpoints, WAV output and selections. The actor receives an immutable `ServiceConfiguration`. It has no command parser or transport dependency.

1. A `Line` keeps the original text, optional spoken reading, role, script ID and take ID. Explicit settings override speaker defaults.
2. A `Take` freezes the source, role version and effective `SpeechRequest` or a per-item error. The [plan](../Sources/IrodoriJobs/Job.swift) stores the full round and the revisions needed for recovery.
3. One service owns one engine and one bounded FIFO. It releases actor isolation during device work and long polling. A synchronous audition uses the same engine when idle. One-off and queued work never compete for that engine.
4. For each success, the writer publishes the WAV and metrics atomically, then appends one complete journal row. Recovery skips committed indices. Reordering by adapter changes completion order only. The final manifest restores input order.
5. Selection maps `(job_id, line_id, take_id)` to an existing clip. Editing tools can use exact frame counts and choose their own timing.

The file journal supports incremental readers and recovery with a single exclusive writer. An internal speech-engine protocol lets tests inject deterministic failures and interruption. [Job format and transitions](Jobs.md#versioning-and-recovery) are shared by Swift, CLI and MCP.

## Adapters and local ownership

[The CLI](../Sources/IrodoriCLI) supports direct calls and a local MCP client. [The server](../Sources/IrodoriMCP) maps six tools to the service. The internal `IrodoriCommand` target under the CLI holds shared options, JSON envelope types, stdout isolation and Unix sockets. This keeps client paths and protocol-specific limits out of the job library.

A dedicated stdio server follows its client lifetime. A shared local process can outlive client sessions and amortize startup. Both use paths on the same computer. Same-user socket checks and fixed alias registration keep the trust boundary local. Anyone connected under that account can access the same job store. [Connection details](MCP.md)

## Scope

Model download, installation, training and conversion belong to external tools. Local paths and explicit revisions make offline execution and reproducible deployments possible without a model registry. The project does not provide a generic backend framework, remote job cluster, network API or audio editor. Performance experiments stay separate from the inference targets.
