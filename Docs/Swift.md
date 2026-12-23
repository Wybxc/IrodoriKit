# Swift integration

Use Xcode with Swift 6.3 or later, the Metal Toolchain and an Apple Silicon Mac with macOS 15 or later. The [example](../Examples/SwiftClient/Package.swift) is a separate Swift package that consumes both library products.

## Add the dependency

For an external application, use a released version. Include `IrodoriJobs` only if you need a recording queue, named speakers or disk-backed takes.

```swift
// swift-tools-version: 6.3
import PackageDescription

let package = Package(
    name: "Narration",
    platforms: [.macOS(.v15)],
    dependencies: [
        .package(url: "https://github.com/Wybxc/IrodoriKit.git", .upToNextMinor(from: "0.3.0")),
    ],
    targets: [
        .executableTarget(name: "Narration", dependencies: [
            .product(name: "IrodoriKit", package: "IrodoriKit"),
            .product(name: "IrodoriJobs", package: "IrodoriKit"),
        ]),
    ]
)
```

Use an Xcode build so the MLX Metal shaders are compiled and bundled. Apply [MLX.xcconfig](../Config/MLX.xcconfig) across the build, including the Cmlx dependency. For an external package, copy that file next to your manifest and pass `-xcconfig MLX.xcconfig`. Set `MLX_ENABLE_TF32=0` before launching if comparing with the CLI's FP32 results. The libraries leave the host environment untouched.

## Synthesize a WAV

```swift
import Foundation
import IrodoriKit

let root = URL.applicationSupportDirectory.appending(path: "IrodoriKit/models")
let options = EngineOptions(model: root.appending(path: "fp16"),
                            codec: root.appending(path: "standard"))
let engine = try await IrodoriEngine(options)
let clip = try await engine.synthesize(.init(text: "おはようございます。", seed: 42))
try clip.wav().write(to: URL(fileURLWithPath: "hello.wav"), options: .atomic)
```

Supply URLs explicitly. The SDK does not read `IRODORI_HOME`. The example above selects the standard CLI location. A custom `model` URL can point to a directory or a single upstream `.safetensors` file. Set `options.tokenizer` to override local tokenizer discovery. The `codec` and `referenceEncoder` URLs accept prepared folders or local codec snapshots.

To use FP16 in memory with an original FP32 export, create the engine with these options.

```swift
let converted = EngineOptions(model: root.appending(path: "fp32/model.safetensors"),
                              codec: root.appending(path: "standard"), dtype: .fp16)
```

`converted.inspect().precision` reports `"fp32"` on disk. An engine created with `try await IrodoriEngine(converted)` reports `"fp16"` in `engine.precision` and `clip.metrics.precision`. Omit `dtype` to retain the original FP16 or FP32 weights. The source files stay unchanged.

Use `options.inspect()` for an explicit lightweight file check. Keep the engine alive between calls to amortize model loading. A `Speech` contains Float samples, sample rate, normalized text, optional caller ID and stage metrics. Its `wav()` method returns mono PCM16 data. It leaves path selection to the caller.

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

`.serial` and `.pipeline` are explicit overrides. The [scheduler](Architecture.md#scheduling) chooses automatically by default. The callback receives complete clips in input order and is awaited before the next delivery. Use an actor or another synchronized store for shared state captured by the `@Sendable` closure.

### Concurrency and failure

- The engine is `Sendable`. Separate calls may interleave at actor boundaries. There is no global FIFO. Lookahead and output order are bounded **per batch**. Concurrent callers can increase memory use. Use a single caller or `InferenceService` for one device queue.
- A throwing sink or synthesis error stops that batch. Clips already handed to the caller remain theirs. An adjacent stage may have started. Do not rely on a particular number of callbacks when an input is invalid.
- Cancellation is cooperative. In-flight device work may finish before cancellation is observed. Cancellation and throwing sinks leave the engine usable. An independent call is unaffected.
- For a full round that should keep successful lines after an individual failure, use a job. A synchronous `service.run` call instead fails the entire short batch and removes its fresh output directory.

## Work with jobs directly

```swift
import IrodoriJobs

let output = URL(fileURLWithPath: "recordings", isDirectory: true)
let config = try ServiceConfiguration(
    engine: options, output: output,
    speakers: ["host": Speaker(voice: "明るい女性の声。", seed: 7)],
    modelRevision: "9979d5f4ee39f402815b32dd55e334a848c206bb",
    decoderRevision: "v0.1.0", idleSeconds: 300)
let service = InferenceService(config)
let receipt = try await service.submit(Submission(items: [
    Line(text: "次はAIの話です。", lineID: "7", takeID: "A", speaker: "host",
         reading: "次はエーアイの話です。"),
], requestID: "scene-one"))

var page = receipt
repeat {
    page = try await service.status(StatusQuery(receipt.jobID, after: page.nextCursor, wait: 5000))
    for event in page.events { print(event.lineID, event.takeID, event.state) }
} while page.hasMore || !page.state.finished
await service.shutdown()
```

This example creates a service that owns its own engine. In an application using jobs, use `service.run` for auditions so the two operations share a model. Call `startJobs()` to recover pending work at startup, or allow the first job operation to open the store. The default policy is `.allPending`. With `.requestedOnly`, requesting a pending job via `status` resumes just that job. Use `InferenceService.offlineStatus(_:output:)` for a read-only lookup.

Call `cancel(_:)` to end a job. Interrupting a client waiting for a page leaves the job running. Use `shutdown()` when done to pause queued work and close the writer. Create a new service for the next session. `JobPlan.read(jobID:output:)` returns the saved lines and resolved requests. `resolvePicks(_:output:)` locates selected takes without rendering.

## Run the example package

Set up [local assets](GettingStarted.md) first. From a checkout, use the local package reference to exercise the working tree.

```sh
cd Examples/SwiftClient
xcodebuild build -scheme IrodoriExample -configuration Release \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath .build/xcode \
  -xcconfig ../../Config/MLX.xcconfig CODE_SIGNING_ALLOWED=NO
EXAMPLE=.build/xcode/Build/Products/Release/IrodoriExample
DATA_ROOT="${IRODORI_HOME:-$HOME/Library/Application Support/IrodoriKit}"
"$EXAMPLE" speak "$DATA_ROOT/models" "$DATA_ROOT/auditions"
"$EXAMPLE" job "$DATA_ROOT/models" "$DATA_ROOT/recordings"
```

### Check the published package

For an independent test, copy the [manifest above](#add-the-dependency) into a new directory as `Package.swift`, put the [example source](../Examples/SwiftClient/Sources/IrodoriExample/main.swift) in `Sources/Narration/main.swift` and copy `Config/MLX.xcconfig` next to the manifest. Use the build command above with `-scheme Narration` and `-xcconfig MLX.xcconfig`. Run the resulting `Narration` executable in both modes.

A successful check produces one 48 kHz greeting, two distinct takes and a schema 1 manifest. The command archive uses the [pinned graph](../Package.resolved). Your application controls its own resolution.

See [compatibility and testing](../CONTRIBUTING.md) for the pre-1.0 API policy.
