# Troubleshooting

## The command cannot start

- Check `uname -m`, `sw_vers -productVersion` and `irodori --version`. Use an arm64 terminal on Apple Silicon with macOS 15 or later.
- The release is ad hoc signed, without Apple notarization. If your machine restricts downloaded commands, [build the source](GettingStarted.md#build-from-source) under your local development policy.

## The command starts but MLX cannot find default.metallib

The first GPU operation loads compiled Metal kernels from `mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib`. Xcode builds this library for the [MLX Swift dependency](https://github.com/ml-explore/mlx-swift/blob/0.33.0/Package.swift#L237-L238) with the project's [Metal settings](../Config/MLX.xcconfig). The CLI and server share a copy. A version check can succeed even if this file is missing.

Keep the whole `bin` folder together. The archive includes a relative `mlx.metallib` link to that file so [MLX can locate it beside the executable](https://github.com/ml-explore/mlx/blob/36969c094354086e15d2a327a9c50feb20b9cf11/mlx/backend/metal/device.cpp#L197-L246) even when a package manager symlinks the commands elsewhere. For a source build, put Xcode's products folder directly on `PATH`. If the bundle is missing, extract it from the matching release or rebuild with Xcode. Installing a separate MLX distribution does not supply this Swift package bundle.

## Xcode or Metal build errors

Run `xcodebuild -version` and `xcrun metal --version`. Use a full Xcode installation with Swift 6.3+ and install the Metal Toolchain in Xcode's Components settings if missing. From the repository root, `xcodebuild -list` should include `IrodoriKit-Package`. The initial build needs access to the Swift package dependencies.

Use the documented `-xcconfig` for all targets. A Release build with LLVM coverage instrumentation can leave `.profraw` files and distort timings. Check for overriding flags before comparing timings. Use a fresh `-derivedDataPath` to isolate stale build settings.

## Missing models or incompatible graphs

1. Run `irodori info` with exactly the paths and precision used for synthesis. A host launching an MCP process may have a different working directory and environment. Use absolute paths in its configuration.
2. Check `assets.missing` and `assets.issue`. Compare `assets.precision`, derived from the header, with the configured precision. Use `--precision fp32` for the original and `fp16` for the conversion. Check [the layout](Models.md#file-layout).
3. If short clips work but longer clips fail on the standard decoder, check `decoder_stage_2_2d_fixed_w768.mlmodelc/weights/weight.bin`. Its source is the 128-wide graph. See [setup](GettingStarted.md#prepare-the-default-assets) for the copy command.
4. The Fast Decoder requires both ANE64 and ANE128 graphs. Core ML may report an ANE compilation error yet produce a complete WAV. Inspect the process exit code and output frames. A successful render does not prove Neural Engine placement.
5. For a reference, use a non-silent 48 kHz mono or stereo file, at most 30 seconds, and install the reference encoder. Check that an effective line has only one of a description and a recording.

## The voice or reading is wrong

Set `reading` to a phonetic rendering and retain the original in `text`. Check speaker defaults, adapter aliases, seed and the effective request in `metrics/NNNN.json`. A fixed `seconds` that is too short for the text can hurt intelligibility. Try the predicted duration. Test without the adapter to isolate a PEFT compatibility problem.

## A session or job is stuck

- Use `irodori info --connect "$SOCKET"` to inspect a **live** service. An offline `status` can retain `running` after an interrupted process. Resume locally or restart a service with the same paths, speaker profiles and revision labels.
- A busy engine still accepts queued work up to its configured limit. A busy store means another process owns this output root. Connect to that service or choose a different directory. Preserve the writer lock.
- If a socket cannot open, choose a short name inside a private directory owned by your user. Both endpoints must run as the same macOS user. Check that the `--listen` process is running first.
- For `blocked` or `request_id conflict`, compare the saved plan and current bindings. Restore the original inputs to resume. Use a new request ID and a parent job ID for changed takes.
- Poll from `next_cursor`. A page with no events can mean a timeout. See [job transitions](Jobs.md#versioning-and-recovery) and [MCP lifecycle](MCP.md) before retrying.

If reporting a problem, follow [the contribution guide](../CONTRIBUTING.md). Keep private voices, prompts and file paths out of public logs.
