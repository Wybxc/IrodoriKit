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

## Installation and downloads

- If `prepare`, `doctor` or `--play` is unrecognized, run `type -a irodori` and `irodori --version`. Upgrade with `brew upgrade wybxc/tap/irodorikit` and check that your shell finds 0.3.0 or newer. Older archive or source directories on `PATH` can take precedence.
- If `hf` is missing, install it with `brew install hf`. If the snapshot command does not return one local directory, check `hf version`, upgrade the [external CLI](https://formulae.brew.sh/formula/hf) and rerun the download. Keep the quotes around paths and wildcard patterns. Preparing an already downloaded directory does not require an internet connection.
- `Destination exists` protects the installed codec. Check the current copy with `irodori doctor`. To try another snapshot, prepare it into a new directory and point `--codec` or `--encoder` there. A cache symlink needs its original blob. A prepared copy is self-contained.
- If an upgrade appears to hide your models or jobs, follow [existing installations](GettingStarted.md#existing-installations). Check the Apple Silicon Homebrew prefix with `brew --prefix` and the actual command location with `command -v irodori-mcp`.

## Missing models or incompatible graphs

1. Run `irodori doctor` with the same model and decoder flags used for synthesis. Compare the printed locations with your files. GUI clients may need explicit absolute paths when using a custom root. For the shared service, use `irodori info --connect "$SOCKET"`.
2. In `irodori info`, check `assets.missing`, `assets.issue` and the local `paths` map. `--precision` chooses a subdirectory. `--model` selects an exact file or directory. `--dtype` changes the in-memory dtype. Different values for `assets.precision` and `precision` are expected when casting. See [precision](Models.md#precision).
3. A custom checkpoint needs a matching tokenizer and complete v5 Small RF inference weights. A missing tokenizer can be supplied with `--tokenizer DIR`. A multi-head output often indicates a PDD checkpoint. Changing precision cannot change the sampler.
4. If longer clips fail, check the [standard decoder snapshot](Models.md#standard-decoder). The pinned 768-wide graph shares weights with the 128-wide graph. The loader handles the absent shared file. Empty files and incomplete graph directories still need a fresh download.
5. The Fast Decoder requires both ANE64 and ANE128 graphs. Core ML may report an ANE compilation error yet produce a complete WAV. Inspect the process exit code and output frames. A successful render does not prove Neural Engine placement.
6. For a reference, use a non-silent 48 kHz mono or stereo file, from 40 ms to 30 seconds, and [prepare the encoder](Models.md#reference-audio). Choose one of a voice description and a recording.

## Playback and output files

`--play` runs `afplay` locally after writing the WAV. Check the selected audio output and the path in `files[0].path` if playback fails. The saved file remains available. `--out FILE.wav` needs an unused filename. `--output DIR` controls the managed artifact directory.

## The voice or reading is wrong

Set `reading` to a phonetic rendering and retain the original in `text`. Check speaker defaults, adapter aliases, seed and the effective request in `metrics/NNNN.json`. A fixed `seconds` that is too short for the text can hurt intelligibility. Try the predicted duration. Test without the adapter to isolate a PEFT compatibility problem.

## A session or job is stuck

- Use `irodori info --connect "$SOCKET"` to inspect a **live** service. An offline `status` can retain `running` after an interrupted process. Resume locally or restart a service with the same paths, speaker profiles and revision labels.
- A busy engine still accepts queued work up to its configured limit. A busy store means another process owns this output root. Connect to that service or choose a different directory. Preserve the writer lock.
- If a socket cannot open, choose a short name inside a private directory owned by your user. Both endpoints must run as the same macOS user. Check that the `--listen` process is running first.
- For `blocked` or `request_id conflict`, compare the saved plan and current bindings. Restore the original inputs to resume. Use a new request ID and a parent job ID for changed takes.
- Poll from `next_cursor`. A page with no events can mean a timeout. See [job transitions](Jobs.md#versioning-and-recovery) and [MCP lifecycle](MCP.md) before retrying.

If reporting a problem, follow [the contribution guide](../CONTRIBUTING.md). Keep private voices, prompts and file paths out of public logs.
