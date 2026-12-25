# Use the inference engine

These examples use the development branch. For the released string-based voice API, see [v0.6.0](https://github.com/Wybxc/IrodoriKit/blob/v0.6.0/Docs/Swift/Inference.md).

Use `IrodoriKit` when your application owns the audio and the lifetime of each request. The [starter project](GettingStarted.md) supplies `model` and `codec` URLs. The examples here use those URLs and import `Foundation` and `IrodoriKit`.

## Choose the model and decoder

Read `let profile = engine.profile` or use `options.inspect().profile` before loading weights. Inspection returns `nil` when the checkpoint cannot be identified. A `ModelProfile` groups `family`, `generator`, `samplingSteps`, `codecID` and `capabilities`. For 0.5.0 see the [tagged guide](https://github.com/Wybxc/IrodoriKit/blob/v0.5.0/Docs/Swift/Inference.md).

Use `supportsCaption`, `supportsVoice`, `supportsStyle`, `supportsReference`, `supportsEmbedding`, `supportsLongText` and `supportsContinuation` to decide which controls to show. Allow at most one field per group in `exclusiveInputs`. Call `try profile.capabilities.validate(request)` to check conditioning independently of local files. For example, when `supportsCaption` is true, use `SpeechRequest(text: "🤭こんにちは。", caption: "落ち着いた女性。")`.

```swift
let options = EngineOptions(model: model, codec: codec, dtype: .fp16)
let report = options.inspect()
if let issue = report.issue { print(issue) }
for file in report.missing { print("Missing", file) }

let engine = try await IrodoriEngine(options)
print("Weights on disk", report.precision ?? "unknown")
print("Runtime weights", engine.precision)
```

Inspection is optional. It reads local metadata without creating an engine. A successful initializer loads the model, tokenizer and decoder. Additional graphs or voice assets may load on first use.

| `EngineOptions` property | Supply |
|---|---|
| `model` | A directory containing `model.safetensors` or a single [upstream export](../Models/CustomModels.md) |
| `tokenizer` | An optional override for the matching tokenizer directory |
| `codec`, `decoder` | Detect the [decoder](../Models/Compatibility.md#decoders-and-reference-encoder) from the supplied directory. Standard wins when both are present. Pass `.fast` to select Fast explicitly |
| `gpuDecodeFraction` | Set on a mutable options value before engine creation. Defaults to `0`. For an [optimized standard decoder](../Models/Setup.md#get-the-standard-decoder), try `options.gpuDecodeFraction = 0.40` on M5 Pro for PDD2 pipelines or `0.30` for MF/PDD4. Keep RF and M4 pipelines at zero. [Measurements](../Performance/Decoder.md). |
| `dtype` | Omit for stored FP16 or FP32. Pass `.fp16` or `.fp32` for an in-memory cast |
| `adapters`, `references`, `embeddings` | Maps from caller-chosen aliases to adapter directories, recordings and Speaker Inversion files |
| `referenceEncoder` | A local encoder URL when using recordings |
| `referenceCache`, `referenceEncoderRevision` | Optional private feature cache and the identity of its encoder |

Set options before creating the engine. To change the checkpoint or decoder, construct a new engine. Switching registered voices between calls uses the existing one.

## Get samples or WAV bytes

```swift
let request = SpeechRequest(
    text: "また明日。", id: "outro",
    voice: .description("明るい女性の声。"), style: "穏やかに。", seed: 7)
let clip = try await engine.synthesize(request)
print(clip.normalizedText, clip.sampleRate, clip.samples.count, clip.duration)
let data = clip.wav()
```

`SpeechRequest.text` is the spoken form. Resolve alternate readings in your app or use a [Line](../Reference/SpeechRequests.md#keep-the-script-and-spoken-form). The engine returns a `Speech` with the optional caller ID, normalized transcript, mono Float samples and timing metrics. `wav()` encodes mono PCM16, attenuating the signal when needed to avoid clipping. Your code decides where to play or save the data.

Stage timestamps use monotonic seconds. `clip.metrics.frames` counts **latent frames**. For an audio timeline use `clip.samples.count` and `clip.sampleRate`. Short-call and job JSON use PCM frames for file lengths.

## Register voices once

Use your own PEFT folder, authorized recording and reference graph directory. Supply the three URLs as `adapterURL`, `recordingURL` and `encoderURL`. This configuration replaces the starter's options if you need those voices.

```swift
let voices = EngineOptions(
    model: model, codec: codec,
    adapters: ["lead": adapterURL],
    references: ["studio": recordingURL],
    referenceEncoder: encoderURL)
let cast = try await IrodoriEngine(voices)
let take = try await cast.synthesize(.init(
    text: "いらっしゃいませ。", voice: .recordings(["studio"]),
    style: "親しみを込めて。", adapter: "lead", seed: 7))
```

The next request can select another registered voice. To use the base checkpoint, omit the adapter. See [conditioning and cache rules](../Reference/Voices.md).

## Render an ordered batch

```swift
let lines = [
    SpeechRequest(text: "こんにちは。", id: "a", seed: 1),
    SpeechRequest(text: "また明日。", id: "b", seed: 2),
]
let schedule = try await engine.batch(lines, mode: .auto) { index, speech in
    let file = URL(fileURLWithPath: "line-\(index).wav")
    try speech.wav().write(to: file, options: .atomic)
}
print(schedule.rawValue)
```

The result is the selected schedule. With `.auto`, two or more standard-decoder requests use the pipeline. A single request and all Fast batches run serially. Use `.serial` or `.pipeline` to override. An empty array emits nothing.

Set `options.microBatchSize` before constructing the engine to cap the number of lines sampled together (1–8). On the standard RF pipeline the default is two compatible lines. A value of 1 keeps the overlap with decoding and disables shared sampling. This can reduce time to the first clip. See [grouping and numerical differences](../Internals/Scheduling.md#which-lines-share-a-tensor).

## Concurrency and failure

- The engine is `Sendable`. Separate calls can interleave. One batch delivers a complete `Speech` for each successful item in input order, with zero-based indices. There is no ordering guarantee across calls.
- The `@Sendable` sink is awaited before the next delivery. Use an actor or another synchronized store for mutable state. Avoid retaining every waveform in a long batch. Slow sinks limit the rate of delivery.
- A failing input, device error or throwing sink ends the batch. Previously delivered clips stay with the caller. Validation and lookahead can occur before delivery, so an invalid item does not guarantee a particular number of prior callbacks.
- Cancel the calling task to request a stop. Cancellation is cooperative. An in-flight stage may finish first. Cancellation or a throwing callback leaves the engine available for subsequent calls. Independent calls continue.

## Manage engine lifetime

Keep one engine for repeated auditions. Each additional engine has its own weights and decoder state. The lookahead bound applies per batch. To bound total outstanding work, serialize submissions in your application or use [one recording service](RecordingJobs.md).

When finished, let work return, release retained clips and drop the last engine reference. The allocator can retain caches. Process memory need not fall immediately.

[Request fields](../Reference/SpeechRequests.md) · [Deployment](Deployment.md) · [Scheduling details](../Internals/Scheduling.md)

## Voice sources and continuation on main

Use a checkout of main for these APIs. Register URLs in `EngineOptions` before creating the engine. Only recordings need a reference encoder. Use the alias in the request.

```swift
var settings = EngineOptions(model: model, codec: codec)
settings.references = ["a": firstURL, "b": secondURL]
settings.referenceEncoder = encoderURL
settings.embeddings = ["host": embeddingURL]
let studio = try await IrodoriEngine(settings)
let cloned = try await studio.synthesize(.init(text: "朝です。", voice: .recordings(["a", "b"])))
let line = try await studio.synthesize(.init(text: "昼です。", voice: .embedding("host")))
```

For v5, `continuation: .init(audio: "a", originalText: "朝です。")` uses an existing recording. To continue generated speech, retain the previous segment in memory without decoding and re-encoding a WAV.

```swift
let first = try await studio.synthesizeSegment(.init(text: "あの日のことは、"))
let next = try await studio.synthesizeSegment(.init(text: "今でもよく覚えています。"),
                                              following: first.history)
let newAudio = next.speech.samples
```

Each call uses one pass and returns history for that segment alone. Use the same model and voice settings. The engine rejects a history whose `codecID` differs from the model’s. History contains private speech features. Release it when done. For long text, ordinary `synthesize` uses [automatic splitting](../Reference/SpeechRequests.md#read-long-text). Set `split: .single` to opt out.
