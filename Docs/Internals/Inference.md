# How an utterance becomes audio

This guide follows [IrodoriEngine](../../Sources/IrodoriKit/Engine.swift) through a v5 Small request. For accepted files see [model compatibility](../Models/Compatibility.md). For caller behavior see [Swift inference](../Swift/Inference.md).

V4.1 shares the sampler loop, scheduling and codecs. Its frontend splits rare tokens and handles emoji, with a separate caption sequence. Reference encoding drops an incomplete final patch. The [v4 duration predictor](../../Sources/IrodoriKit/Model/IrodoriV4Duration.swift) uses encoded text, speaker and caption states. The v5 text controls and duration features below apply only to v5.

## Load an export

[Asset inspection](../../Sources/IrodoriKit/Model/AssetReport.swift) can report missing files and inspect the safetensors header without creating an engine. Synthesis goes further. It opens the tokenizer and installs actual tensors in the sampler.

1. [Checkpoint.swift](../../Sources/IrodoriKit/Model/Checkpoint.swift) first checks for embedded `config_json`. An upstream export takes precedence over a neighboring `config.json`. Encoder settings come from the embedded encoder metadata, the nested configuration or a local sidecar. An MLX export without embedded settings uses `config.json`.
2. Wrapper prefixes and parameter names are mapped into the MLX module tree. The output projection has 32 channels for RF and MF, 128 for PDD4 and 64 for PDD2. The loader rejects duplicate mapped keys and checks the tensors against the model.
3. An explicit runtime dtype casts the floating-point parameters in memory. The duration predictor's bracket codes stay Int8. The engine keeps the checkpoint untouched and retains the original parameter handles for later adapter changes.

The model repository and training revision are unnecessary for this process. The loader needs the actual encoder configuration and a compatible local vocabulary. The command layer's [revision labels](../Models/CustomModels.md#label-custom-assets-for-jobs) identify saved jobs.

## Match the codec

[CodecSpec](../../Sources/IrodoriKit/Codec/CodecSpec.swift) describes the latent representation. Both supported families use `dacvae-48khz-v1` with 32 values per 1,920 samples at 48 kHz. Standard and Fast consume the same 25 frames per second and emit 48 and 24 kHz audio respectively. A history carries the codec ID even when two formats could have matching dimensions.

[Decoder assets](../../Sources/IrodoriKit/Codec/DecoderAssets.swift) have a separate package version and fingerprint. The [Hugging Face pin](../../Config/Decoder.json) records the codec ID, revision and archive digest. The original schema-1 DACVAE package predates the ID and resolves by its known package name. An explicit incompatible ID fails validation. Installing updated graphs for the same latent format does not change the identity of the model’s frames.

## Prepare text and references on the CPU

[Frontend](../../Sources/IrodoriKit/Model/Conditioning.swift) protects scoped tags during normalization, applies the tokenizer and inserts tag IDs from the model configuration. The prepared value carries token IDs, normalized text, the request and optional reference features.

For reference audio the frontend looks up a content digest, then checks its in-memory features and optional disk cache. On a miss it loads the reference encoder lazily. The [disk key](../../Sources/IrodoriKit/Model/VoiceIdentity.swift) includes the codec ID, reference limit, recording digest, normalization settings and encoder revision or local path. A missing or unreadable feature entry can be recomputed. Only normalized codec latents are reusable across adapters. The speaker network still runs with the current parameters.

The frontend concatenates per-recording latents in order before applying the speaker patch policy. The sampler retains four recent speaker states per engine, keyed by the effective audio or embedding digest and adapter. Speaker Inversion supplies the complete state, bypassing the audio encoder, speaker network, normalization and summary token. The duration predictor and DiT consume the same state.

## Continue and split

For v5 the duration predictor sees only the new text. The DiT sees both transcripts. History is cropped from the left after predicting the target length. Prefix keys carry patch-start frame positions and target RoPE starts at the real history length. Requests with history run in separate sampling calls. Both decoders take up to 25 history frames and discard the corresponding samples.

[LongText.swift](../../Sources/IrodoriKit/Model/LongText.swift) handles only transcript and predicted-duration overflow. Each take advances its seed in final segment order, including after refinement. With no explicit speaker audio or embedding, the first segment supplies reference latents to the rest. All parts share the original take's cancellation and journal boundary.

A [reproducible FP32 check](../../CONTRIBUTING.md#reproduce-continuation-parity) on M5 Pro used the [upstream PyTorch code](https://github.com/Aratako/Irodori-TTS/tree/7f0f5ff6230574677b7cdfe6152fce781a02e3f4) with the same 103 synthetic history frames, 16-token test embedding, encoded text states and initial noise as Swift. For a 48-frame target, relative L2 error was 7.71e-7 for the prefix and 2.36e-6 (PDD2), 1.67e-6 (PDD4), 1.71e-6 (MF) for final v5 latents. This isolates prefix encoding and sampling. It does not establish voice similarity or waveform equivalence.

## Select a voice without accumulating changes

MLX module updates mutate parameter objects. The sampler therefore retains base handles outside the live module tree. [Adapter.swift](../../Sources/IrodoriKit/Model/Adapter.swift) maps each A/B pair to its target and computes `W + (alpha / rank) × (B × A)` in FP32 before casting back to the target dtype.

Switching from A to B computes B from the base, then restores keys unique to A. Switching back to the base restores all patched keys. The sampler owns selection and generation together, so another request cannot change weights mid-utterance. See [voice conditioning](../Reference/Voices.md) for user-visible behavior.

## Sample the latent on MLX

The sampler encodes text, voice and style conditions after selecting the adapter. It predicts duration or uses the supplied target and constructs seeded noise for the requested frames.

For the original RF checkpoint, the sampler runs classifier-free guidance.

- The [flow loop](../../Sources/IrodoriKit/Model/Sampling.swift) follows a decreasing [time schedule](../../Sources/IrodoriKit/Model/Sampling.swift). The standard configuration has 40 steps. The integrator and classifier-free guidance use FP32. DiT inputs follow the projection dtype to avoid promoting FP16 weights at every step.
- Timestep modulation and rotary tables are built once for the utterance. When context caching is enabled, projected keys, values and masks are reused across steps. Packs depend on the active guidance branches. Crossing the speaker scaling threshold invalidates them.
- MLX submits one step ahead, waits on prior work and evaluates the final latent before it leaves the sampler. This overlap within a request is separate from the [pipeline across requests](Scheduling.md).

MLX compiles the pointwise operations for SwiGLU, gated residuals, attention gates and per-head normalization. The compiled functions receive all variable weights as arguments. One-dimensional RMS scales use MLX's fused normalization kernel. This keeps LoRA switching independent of graph compilation.

The [distilled loop](../../Sources/IrodoriKit/Model/Sampling.swift) projects one full context per request. Both families already include guidance in their weights.

- PDD retains RF metadata. The projection width selects two or four steps. At step `i` the sampler reads channels `32i ..< 32(i+1)`, then integrates in FP32 on a cosine grid.
- MeanFlow carries a second time projection. Add its embedding of the positive interval (0.25) to each time condition before splitting modulation. The update uses a negative step (−0.25) and keeps the model dtype.

A predicted duration can be trimmed at a detected silent tail when configured. The sampler checks for finite values and exports a contiguous `[frames, 32]` array of Float values. At 25 frames per second, four seconds require 12,800 bytes at this boundary.

## Decode, crop and return

| Path | Execution |
|---|---|
| [Standard 48 kHz](../../Sources/IrodoriKit/Codec/StandardDecoder.swift) | The CPU runs stage 0. Later stages use Core ML with CPU and Neural Engine enabled. Overlapping windows are cropped before joining. The decoder reuses each graph’s input buffer. Stage 2 can finish a wide pass with up to three 128-wide windows for a short tail. This may load the narrow graph on first use. |
| [Fast 24 kHz](../../Sources/IrodoriKit/Codec/FastDecoder.swift) | The ANE128 graph predicts spectral windows. Accelerate reconstructs and combines the waveform on the CPU. |

[CodecAssets](../../Sources/IrodoriKit/Codec/CodecAssets.swift) handles snapshots that share the two stage 2 weight files. Direct loading can materialize the wide graph in temporary storage on first use. Local preparation can instead copy the complete graph set ahead of time. Core ML chooses actual placement within the allowed devices. [Placement estimates](../Performance/Pipeline.md#what-could-explain-longer-stage-times) alone cannot prove ANE execution.

With the [optimized graphs](../Models/Setup.md#get-the-standard-decoder), a stride *s* transposed convolution with a 2*s* kernel becomes a two-tap ordinary convolution with *s* output phases per channel. Interleaving and cropping restores the original sample positions. Stage 3 runs 576-wide ANE windows. An optional GPU worker processes a suffix in parallel using its own model, provider and 1536-wide buffer. Both read the whole Stage 2 signal for 10 positions of context on each internal side. They join synchronously in sample order before the decoder actor can reuse either buffer. The GPU worker allows CPU and GPU. Other FP16 windows allow CPU and ANE.

The decoder converts the 48 kHz target sample count to the output rate, checks finite PCM and removes excess samples. The resulting `Speech` carries complete audio, normalized text and stage timings. WAV encoding and file publication happen outside the sampler.

[Architecture](Architecture.md) · [Scheduling](Scheduling.md) · [Performance](../Performance/README.md)
