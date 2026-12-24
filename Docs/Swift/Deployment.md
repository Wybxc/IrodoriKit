# Ship a macOS application

Start with the [minimal Swift package](GettingStarted.md). The app supplies models and decides where recorded data lives. The library handles inference using those local URLs.

## Build with Metal

Use full Xcode with Swift 6.3 or later. Build for Apple Silicon and macOS 15 or later. Install the Metal Toolchain from Xcode Settings → Components if shader compilation fails because the component is missing. Apple also documents [command-line installation](https://developer.apple.com/documentation/xcode/downloading-and-installing-additional-xcode-components).

Use [MLX.xcconfig](../../Config/MLX.xcconfig) across the dependency graph, including Cmlx. The file selects precise Metal arithmetic and disables release coverage instrumentation. A target-only override may miss dependency targets. For a package build, use the [starter's `xcodebuild` command](GettingStarted.md#run-the-example). For a signed app, keep your own signing and entitlement configuration.

If the build fails, confirm the active Xcode with `xcode-select -p` and `xcodebuild -version`. Check the Metal compilation steps in the build log. A standalone `xcrun metal --version` probe can fail even when Xcode compiles the shaders. Use a fresh Derived Data directory after changing toolchains.

## Find the Metal library

The Swift package builds a resource bundle for [MLX Swift](https://github.com/ml-explore/mlx-swift/blob/0.33.0/Package.swift#L237-L238). Inspect the **exported app** or executable product directory for `mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib`. Preserve package resource bundles when archiving or copying products. The exact location depends on the host target.

If inference reports a missing `default.metallib`, verify the bundle in the distributed copy and test outside Derived Data. The [MLX lookup code](https://github.com/ml-explore/mlx/blob/36969c094354086e15d2a327a9c50feb20b9cf11/mlx/backend/metal/device.cpp#L197-L246) can also load `mlx.metallib` beside the executable. The [command archive](../CLI/Installation.md#release-archive) includes a relative link for symlinked launchers. An installed Homebrew command cannot supply a separate app's resources.

## Choose a model location

1. Decide whether to ship approved assets, import a local folder or obtain them in your own onboarding flow. Check [model and voice permissions](../Models/Compatibility.md#model-terms) before redistributing anything.
2. Resolve readable URLs for the checkpoint, tokenizer and codec. For a sandboxed app, keep user-selected locations accessible for the duration of inference. Put writable recordings and optional reference features in app-controlled storage.
3. For an offline install, include the files behind any cache symlinks. A raw snapshot can use shared graph weights. Preserve its directory layout and allow temporary storage. [Application folder setup](../Models/Setup.md#use-an-application-folder) gives an independent layout.
4. Offer `EngineOptions.inspect()` for setup feedback. Surface missing files or an incompatible header before a large load. Keep version labels with your asset choices if supporting [persistent jobs](RecordingJobs.md).

The SDK takes explicit URLs. It leaves downloading, updates, retention and deletion to the host. Avoid replacing assets while an engine or writer is using them.

## Choose a precision policy

Specify `EngineOptions.dtype` when casting at load time. Compare stored and runtime precision, especially when profiling memory. For reproducibility with the commands' FP32 path, set `MLX_ENABLE_TF32=0` in the process environment before initializing MLX. The libraries leave host settings alone. Record your lockfile and target hardware when comparing builds.

## Bundle a local decoder

Extract the [verified archive](GettingStarted.md#get-the-standard-decoder) into the **host target** at `Resources/Decoder/`. Preserve `manifest.json`, `standard/`, `NOTICE` and `LICENSES/`. Keep each compiled directory intact. In a Swift package host, add this argument to the target.

```swift
resources: [.copy("Resources/Decoder")]
```

Resolve it in the host target, which owns `Bundle.module`. In an Xcode app, copy the Decoder folder as a directory resource and use `Bundle.main` instead.

```swift
guard let url = Bundle.module.url(forResource: "Decoder", withExtension: nil) else {
    throw CocoaError(.fileNoSuchFile)
}
let assets = try DecoderAssets(directory: url)
let options = EngineOptions(model: modelURL, codec: assets.directory, decoder: assets.kind)
let engine = try await IrodoriEngine(options)
```

The SDK does not use Homebrew or CLI search paths. If the host fetches assets at first launch, pin the [archive revision and SHA-256](../../Config/Decoder.json), check the archive before unpacking, then validate the staged directory with `DecoderAssets` before moving it into Application Support. The file manifest alone cannot authenticate an untrusted archive. Leave an installed package immutable while a job is active.

## Verify the exported build

- Run the exported Release product from a different directory, away from the checkout and Xcode products. For an offline app, disconnect from the network for this test.
- Load a model and render a short line. Check nonempty samples, the expected sample rate and audible playback. Merely launching the app does not exercise Metal.
- Render a four-second line with the standard decoder so the wide graph is exercised. If supported, repeat with a registered adapter or recording and then return to the base voice.
- For a recording UI, close and reopen the app. Read the manifest and resolve a selected take from the same output directory.
- Test a missing or revoked model location. Offer a new selection and recreate the engine when the location changes.

[Build and check the standalone client](../../CONTRIBUTING.md#check-the-swift-client) · [Inference lifetime](Inference.md#manage-engine-lifetime) · [Documentation](../README.md)
