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

Arrows show who calls whom. [Package.swift](../../Package.swift) defines two public libraries. An application that needs samples can depend on just `IrodoriKit`. An application that also manages recordings can embed `IrodoriJobs` directly.

## Where a change belongs

| Change | Start here | Boundary |
|---|---|---|
| Checkpoint support, tokenizer, LoRA, MLX, Core ML | [IrodoriKit](../../Sources/IrodoriKit) | Local URLs and `SpeechRequest` in, `Speech` out |
| Speaker defaults, take identity, recovery, clip selection | [IrodoriJobs](../../Sources/IrodoriJobs) | `ServiceConfiguration` and `Submission` in, receipts, events and files out |
| Command defaults, socket framing, stdout separation | [IrodoriCommand](../../Sources/IrodoriCLI/Command) | Internal helpers shared by the executables |
| Terminal flags, playback and exports | [irodori](../../Sources/IrodoriCLI) | Local service calls or a client connection to an existing listener |
| Protocol sessions, tool schemas, progress and Tasks | [irodori-mcp](../../Sources/IrodoriMCP) | One service can serve several sessions |
| Timing, power sampling and analysis | [Benchmarks](../../Benchmarks/README.md) | Experiments run outside production inference |

## Why the runtime is specialized

The original v5 Small rectified-flow sampler supports captions and compatible PEFT adapters. Keeping its sampling schedule makes [comparisons with the original MLX implementation](../Performance/Comparison.md) meaningful. A distilled generator changes that workload. A compatible decoder can be reused independently.

MLX keeps the sampler flexible across durations and adapter changes. Core ML can reuse compiled graphs for audio decoding. Contiguous host latents are the boundary between them. [Inference](Inference.md) follows one utterance through both systems. [Scheduling](Scheduling.md) explains how adjacent utterances can overlap.

## From a script to a clip

1. The app or command supplies a configuration. [Line resolution](../../Sources/IrodoriJobs/Plan.swift) applies the speaker defaults and produces the spoken request. The engine receives the reading. The job keeps the script.
2. A [job plan](../../Sources/IrodoriJobs/Job.swift) saves the inputs, resolved takes and relevant asset identities. The service can reopen work after the initiating client is gone.
3. [InferenceService](../../Sources/IrodoriJobs/Service.swift) owns the queue and engine. The service delivers each result to [one writer](JobPersistence.md). A short audition can use the same engine while idle.
4. [Clip selection](../../Sources/IrodoriJobs/Selection.swift) maps a job, line and take to a completed file and its timing. An editor can select across rounds without running inference.

## Who owns the process and the files?

The command layer resolves the Mac data directory. Libraries receive explicit URLs so an app can own its assets, use an existing export or run offline. Training, conversion, downloading and model distribution are outside the runtime.

[ServiceModels](../../Sources/IrodoriJobs/ServiceModels.swift) binds local names and explicit checkpoint paths to configurations. The catalog caches observations of discovered files separately from accepted bindings. A catalog or detail query can see a training export in progress. A changed file invalidates the observation. A rejected request leaves the folder free to change. An accepted render, a published job or a successfully restored job binds that discovered ID.

A path registration checks the checkpoint header and required local assets before binding the ID. The display label lives in the shared process and stays outside both model identity and job identity. Header caching applies to the checkpoint. Detail queries recheck the separate dependency files. Registration can run while another client renders because it needs no engine slot. A client can then queue a new checkpoint behind the current job.

One service owns one FIFO and at most one resident engine. Only an accepted synchronous render or the active queue worker can load weights. Each request resolves its own model before rendering or queueing. The default stays fixed across registration, an engine change and idle release. The overview reports service state separately from the model summaries. Only a query for one ID or a successful registration includes that model's delivery guide.

The MCP handshake and tools describe a stable protocol. A [checkpoint inspection](../../Sources/IrodoriKit/Model/AssetReport.swift) supplies the recognized family to the [delivery guide lookup](../../Sources/IrodoriCLI/Command/DeliveryGuide.swift). This keeps model syntax in the response for that target. Loading, switching or releasing an engine requires no MCP renegotiation. A new model family needs loader support and a curated guide. Checkpoints cannot supply instructions or URLs.

A private stdio server follows the client's lifetime. A [local listener](../MCP/SharedService.md) amortizes startup across clients and can keep accepted work running across disconnects. Same-user socket checks match the local paths and trust model. Session state belongs to each connection. Job state belongs to the configured output root.

[Build and contribute](../../CONTRIBUTING.md) · [Public recording contract](../Reference/RecordingJobs.md) · [Documentation](../README.md)
