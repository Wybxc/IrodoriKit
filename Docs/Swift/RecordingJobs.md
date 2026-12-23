# Record and select takes in a Swift app

| Your app needs | Use |
|---|---|
| Samples, a single WAV or an ordered callback per clip | [IrodoriKit](Inference.md) and `IrodoriEngine` |
| Named speakers, persistent work, progress after reconnecting or selections across sessions | `IrodoriJobs` and `InferenceService` |

Add `.product(name: "IrodoriJobs", package: "IrodoriKit")` alongside `IrodoriKit` in the [executable target](GettingStarted.md#create-the-package). No subprocess is required.

## Record a line twice

Keep the imports and the `model` and `codec` URLs from the [starter](GettingStarted.md#create-the-engine). Replace everything from `let options` onward with this recording session. The service owns its engine. For an audition in the same app, call `service.run([line])` while the service is idle.

```swift
import IrodoriJobs

let options = EngineOptions(model: model, codec: codec)
let output = URL(fileURLWithPath: "recordings", isDirectory: true)
let config = try ServiceConfiguration(
    engine: options, output: output,
    speakers: ["host": Speaker(voice: "明るい女性の声。")],
    idleSeconds: 300)
let service = InferenceService(config)
do {
    let submission = Submission(items: [
        Line(text: "おはようございます。", lineID: "1", takeID: "A", speaker: "host", seed: 1),
        Line(text: "おはようございます。", lineID: "1", takeID: "B", speaker: "host", seed: 2),
    ], requestID: "opening-01")
    let receipt = try await service.submit(submission)
    print("Job", receipt.jobID)
    var cursor = 0
    while true {
        let page = try await service.status(StatusQuery(
            receipt.jobID, after: cursor, limit: 16, wait: 5000))
        for event in page.events {
            if let file = event.file, event.state == .ready {
                let url = URL(fileURLWithPath: page.directory).appending(path: file)
                print(event.lineID, event.takeID, url.path)
            }
            if let error = event.error { print(error.code, error.message) }
        }
        cursor = page.nextCursor
        if page.state.finished && !page.hasMore {
            print(page.state.rawValue, page.ready, page.failed, page.cancelled)
            if let error = page.error { print(error.code, error.message) }
            break
        }
    }
} catch {
    await service.shutdown()
    throw error
}
await service.shutdown()
```

The first run writes two WAVs and a manifest. The same submission retrieves the original job, even if its model has since been moved. Use a new `requestID` to apply changed speaker defaults to a new recording. The loop starts at zero even on a replay so it also sees existing takes. For a UI, save the job ID and the cursor after processing each page. The shared [recording contract](../Reference/RecordingJobs.md) defines identity, state and recovery.

## Use multiple checkpoints

This example requires the [development branch](../CLI/Installation.md#multi-model-preview) of both libraries. For a local checkout, use `.package(path: "/path/to/IrodoriKit")` in the example application's dependencies. Keep `config` from the preceding example. Replace the service and recording loop with the following code and set `previewURL` to a compatible checkpoint.

```swift
let previewURL = URL(fileURLWithPath: "/absolute/path/to/step-12000.safetensors")
let models = try ServiceModels(
    base: config, named: ["studio": model],
    defaultID: "studio", revisions: ["studio": "original"])
let service = InferenceService(models: models)
do {
    let preview = try await service.registerModel(
        at: previewURL, revision: "step-12000", label: "Narrator audition")
    print(preview.label ?? preview.modelID, preview.modelVersion ?? "unknown", preview.loaded)
    let catalog = await service.info()
    print(catalog.models.map(\.modelID))
    let audition = try await service.run([Line(text: "また明日。")], modelID: preview.modelID)
    print(audition.modelRevision ?? "unknown", audition.files[0].path)
    let original = try await service.run([Line(text: "おはよう。")])
    print(original.modelID ?? "unknown", original.files[0].path)
} catch {
    await service.shutdown()
    throw error
}
await service.shutdown()
```

`registerModel(at:revision:label:)` returns a `ModelInfo` without loading weights. The optional `label` is display text for this service. The checkpoint path and `revision` determine the ID. It also works while another client renders. For an existing ID use `try await service.info(modelID: id)`. The overview from `await service.info()` separates `models` and `defaultModelID` from `service.loadedModelID` and the queue.

Use `run` for an immediate audition or `Submission(items: lines, modelID: id)` for queued work. Both results identify the resolved model and revision. Omitting `modelID` selects `defaultID`, here `studio`. Set `defaultID` to `nil` to require an explicit target. The service shares the codec, cast and output settings and keeps at most one engine resident.

## Decide who owns the queue

- Keep one service per writable output root. `ServiceConfiguration` binds the model, output, speakers and optional named plans. Supply `modelRevision`, `tokenizerRevision` and `decoderRevision` for your assets. Use `referenceEncoderRevision` on `EngineOptions` when applicable.
- For a persistent app, call `try await service.startJobs()` at startup to open the queue. Otherwise the first job operation opens it. Default recovery is `.allPending`. For an editor that resumes only requested work, initialize with `recovery: .requestedOnly`. Asking for a pending job's status can resume it when the worker is idle.
- For a read-only view, use `try InferenceService.offlineStatus(StatusQuery(jobID), output: output)`. The result is a disk snapshot.
- Cancelling your task while waiting stops that wait. To stop the recording itself, call `try await service.cancel(jobID)`. To pause work and release the writer when the app closes, await `service.shutdown()`. Create a new service next time.

## Resolve a selection without rendering

Use an existing job ID as `jobID` and the same output root. One selection can reference several jobs. Keep one ready take per script position.

```swift
let plan = try JobPlan.read(jobID: jobID, output: output)
let selected = try resolvePicks([
    Pick(jobID: jobID, lineID: "1", takeID: "B")
], output: output)
for clip in selected {
    print(clip.path, clip.metrics, clip.frames, clip.sampleRate)
}
```

`plan.items` includes the source lines and effective requests. Use the selected file's PCM frame count and sample rate to place it on a timeline.

[Example app source](../../Examples/SwiftClient/Sources/IrodoriExample/main.swift) · [Retry or change a take](../Reference/RecordingJobs.md#retry-or-record-a-pickup) · [Deployment](Deployment.md)
