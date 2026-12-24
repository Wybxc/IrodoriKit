# Scheduling independent utterances

[IrodoriEngine](../../Sources/IrodoriKit/Engine.swift) delivers one waveform at a time in request order. The pipeline can sample several compatible lines in one DiT call. Serial mode always samples one line at a time.

## Which lines share a tensor?

On the standard decoder the pipeline tries adjacent pairs for RF. Other configurations default to one row. Set `EngineOptions.microBatchSize` or start the CLI or MCP server with `--micro-batch N` (1–8) to change the upper bound. Use 1 for the previous per-line pipeline. For a Fast Decoder experiment, explicitly select `--mode pipeline` as well.

- A group stays on one adapter. The lines must agree on whether they have reference, voice, style and tag-removal conditions. Their actual text, style, reference, seed and duration can differ.
- Manual and predicted durations are grouped separately. The longest row can exceed the shortest by at most 25% in frames. A conservative budget of 3,200 padded frame positions including guidance copies limits multi-row groups. After encoding, the sampler also checks the longest context, including reference features, captions and plain transcripts. For padded latent length L, padded context width C and row count B including conservative guidance copies, it requires `B × C ≤ 6,400` and `B × L × (L + C) ≤ 2,457,600`. These are workload estimates. Device memory use also depends on precision, caches and kernels. If a group exceeds a budget, the sampler reuses the encoded conditions and runs independent calls.
- Draw noise separately for each unpadded length. Pad projected context and latent keys with an attention mask. Repeat the whole group for each guidance branch, combine corresponding rows, then crop each output to its own duration before decoding.
- Larger matrix shapes and fused operations can change floating-point rounding. Set the row limit to 1 to avoid dependence on neighbouring lines. Keep the same build, weights and settings when comparing takes. A resumed job may have different neighbours when completed clips are skipped.

## What survives a restart?

With **independent** sampling each row has its own DiT input shape. Choose `--micro-batch 1` before submission for fixed-seed comparisons across different scripts. Pipeline overlap remains available. With **grouped** sampling the service prioritizes throughput. Recovery preserves committed clips and may regroup pending rows. A technical retry can likewise change the neighbours of a take. Both modes draw noise from each row's seed and original length. Neither guarantees bitwise equality across runs or hardware.

[Recording jobs](../Reference/RecordingJobs.md#files-and-manifest) expose the policy and per-take execution counters. Use `speech.metrics.sampling?.actualRows` to check for a shared forward pass in Swift. A shared timing interval can include several independent calls.

## Which work can overlap?

| Actor | Mutable state it owns | Work during iteration `i` |
|---|---|---|
| Frontend | Tokenizer, optional reference encoder and reference feature cache | Prepare `i + 1` on the CPU |
| Sampler | MLX model, base parameters and current LoRA | Select weights, encode conditions and sample `i` |
| Decoder | Core ML graphs, windows and inverse FFT resources | Render `i − 1` for delivery |

Each actor serializes its own device work. The sampler passes a host array and small metadata to the decoder. MLX arrays stay on the sampler side. The decoder consumes a complete latent, so the sampler can switch to another speaker without affecting the previous output. See [the inference path](Inference.md).

## Bounded lookahead

For three successive groups, each column shows the work the loop can start together. Column widths do not represent elapsed time.

| Stage | Prepare | First iteration | Second | Third | Drain |
|---|---|---|---|---|---|
| Frontend | Prepare 0 | Prepare 1 | Prepare 2 | | |
| Sampler | | Sample 0 | Sample 1 | Sample 2 | |
| Decoder and sink | | | Deliver 0 | Deliver 1 | Deliver 2 |

The loop starts the previous delivery and next preparation with structured child tasks. It samples the current group and joins both tasks before advancing. The first iteration has no previous latent. A final delivery drains the last one.

The awaited sink applies backpressure. While the caller handles group 0, sampling group 1 and preparing group 2 may already be under way. The loop cannot keep filling an output queue behind a slow callback. Input storage and any samples retained by the caller are separate from this bound.

## Policy and ownership

[BatchMode.resolved](../../Sources/IrodoriKit/Speech.swift) honors an explicit schedule first. In `auto`, a single request has no prior decode to hide. Two ready standard lines were sufficient to improve batch time on both measured Macs. The Fast Decoder has much less work to overlap. The default therefore uses a pipeline for two or more standard requests and serial execution otherwise. It never delays a single request to form a larger batch.

For direct Swift calls, the lookahead and ordering guarantees apply within each batch. Two calls can interleave at the actor boundaries. [InferenceService](../../Sources/IrodoriJobs/Service.swift) adds one queue and exclusive use of the engine for a job or synchronous call. An optional adapter order changes the service's input sequence. The journal maps each result back to its script index.

## Failure boundaries

- The public serial loop validates each request as it reaches it. The pipeline validates the input array before starting. Swift callers should follow the [public error contract](../Swift/Inference.md#concurrency-and-failure).
- The internal pipeline carries a `Result` through each slot. A failed preparation stays at its original index. The public batch rethrows the failure. Jobs use `renderValidated` to record per-item errors and keep neighboring takes.
- Cancellation is checked between stages, during sampling and at other cooperative boundaries. A throwing sink exits the loop. Structured child work is cancelled and joined on exit. A later call can reuse the actors.

A pipeline offers an opportunity for overlap. Core ML placement, host callbacks and background load affect how much occurs. Measure elapsed time, latency and energy with the [benchmark](../../Benchmarks/README.md). Compare with the [size sweep](../Performance/Pipeline.md#scaling-with-queue-depth).

[Architecture](Architecture.md) · [Job persistence](JobPersistence.md) · [Documentation](../README.md)
