# Contributing to IrodoriKit

Start with [the architecture](Docs/Internals/Architecture.md). This package targets v4.1 and v5 Small inference on Apple Silicon. Keep model acquisition and research-only probes external. Keep role resolution and job persistence in `IrodoriJobs` so all clients use the same behavior.

## Build

Use macOS 15 or newer on Apple Silicon, Xcode with Swift 6.3 or later and the Metal Toolchain. Clone the project or use an existing checkout. The first build needs access to the Swift package dependencies.

```sh
git clone https://github.com/Wybxc/IrodoriKit.git
cd IrodoriKit
```

From the repository root, build the package.

```sh
xcodebuild build -scheme IrodoriKit-Package -configuration Release \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath .build/xcode \
  -xcconfig Config/MLX.xcconfig CODE_SIGNING_ALLOWED=NO
export PATH="$PWD/.build/xcode/Build/Products/Release:$PATH"
irodori --version
```

The commands and resource bundles appear in `.build/xcode/Build/Products/Release`. Keep the bundles beside the executables. Xcode applies [the shared configuration](Config/MLX.xcconfig) across the Swift package graph. Use `xcodebuild -list` to check the package scheme. For build failures or missing shaders see [Metal setup](Docs/Swift/Deployment.md#build-with-metal). Continue with [local models](Docs/Models/Setup.md) to run the built commands.

## Check a change

The ordinary checks require no model files. Numerical tests use scoped CPU execution. The job tests inject a deterministic engine. The end-to-end check uses a small local fixture for decoder preparation, a temporary same-user socket and a private stdio process.

```sh
xcodebuild test -scheme IrodoriKit-Package -configuration Release \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath .build/tests \
  -xcconfig Config/MLX.xcconfig -disableAutomaticPackageResolution \
  -parallel-testing-enabled NO CODE_SIGNING_ALLOWED=NO ENABLE_TESTABILITY=YES
python3 Tests/EndToEnd/smoke.py .build/tests/Build/Products/Release
```

[CI](.github/workflows/check.yml) runs these checks and builds the [standalone client](#check-the-swift-client) on pushes to main and pull requests. Keep tests focused on externally observable behavior. Prefer a single test of a job invariant in Swift. Keep end-to-end checks for SDK or process boundaries such as progress notifications, cancellation and disconnects.

## Validate real inference

Use [local files](Docs/Models/Setup.md) that you have permission to use. The following invocation forwards the root into the Xcode test runner. For adapter changes, also set `TEST_RUNNER_IRODORI_LORA` and optionally `TEST_RUNNER_IRODORI_LORA_B` to absolute PEFT directories with an audible effect on ordinary text.

```sh
export TEST_RUNNER_MLX_ENABLE_TF32=0
MODELS="${IRODORI_HOME:-$HOME/Library/Application Support/IrodoriKit}/models"
export TEST_RUNNER_IRODORI_MODELS="$MODELS"
export TEST_RUNNER_IRODORI_PRECISION=fp16
export TEST_RUNNER_IRODORI_DECODER=standard
xcodebuild test -scheme IrodoriKit-Package -configuration Release \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath .build/tests \
  -xcconfig Config/MLX.xcconfig -disableAutomaticPackageResolution \
  -parallel-testing-enabled NO CODE_SIGNING_ALLOWED=NO ENABLE_TESTABILITY=YES

python3 Tests/EndToEnd/smoke.py .build/tests/Build/Products/Release \
  --models "$MODELS" --decoder standard
```

For a tokenizer-only check, set `TEST_RUNNER_IRODORI_V4_TOKENIZER` to the absolute v4.1 tokenizer directory when running the unit tests. This compares token IDs with upstream without loading model weights.

Set `TEST_RUNNER_IRODORI_CHECKPOINT` to an absolute directory or safetensors path to exercise a particular RF, PDD or MF export. Keep `TEST_RUNNER_IRODORI_PRECISION` equal to its storage dtype. Set `TEST_RUNNER_IRODORI_DTYPE=fp16` to test conversion at load time. To check both delivery profiles in one MCP session, add `--v4 /absolute/path/to/v4.1` to the end-to-end command with `--models`.

Repeat with `fp32` and `fast` as appropriate. To exercise loading FP32 weights as FP16, use `TEST_RUNNER_IRODORI_PRECISION=fp32` and `TEST_RUNNER_IRODORI_DTYPE=fp16`. The real tests compare PCM and order across schedules, voice restoration, callback failure and reuse after cancellation. The end-to-end client covers actual WAV output and the difference between MCP task cancellation and a shared proxy disconnect.

Before a release, run both Swift example modes. From a clean directory outside the checkout, follow the [first installation](Docs/CLI/GettingStarted.md), inspect the resolved paths and test both playback and named WAV export. Verify a long enough clip to exercise the 768-wide graph (at least 2.56 seconds). Compare a direct snapshot with a prepared installation at the same seed. For scheduling or numerical changes, include the relevant [paired benchmark](Benchmarks/README.md) and distinguish timing, waveform agreement and perceived quality. Keep latency thresholds and power assertions out of tests.

## Check the Swift client

The [example package](Examples/SwiftClient) depends on the working tree through its own manifest. This catches integration issues outside the library's test target. Start in the repository root. The build needs no model files.

```sh
cd Examples/SwiftClient
xcodebuild build -scheme IrodoriExample -configuration Release \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath .build/xcode \
  -xcconfig ../../Config/MLX.xcconfig CODE_SIGNING_ALLOWED=NO
```

From `Examples/SwiftClient`, run both modes with the default FP16 and standard model layout. For another installation, set `IRODORI_HOME` to an absolute directory containing `models/fp16` and `models/standard` first.

```sh
EXAMPLE=.build/xcode/Build/Products/Release/IrodoriExample
DATA_ROOT="${IRODORI_HOME:-$HOME/Library/Application Support/IrodoriKit}"
"$EXAMPLE" speak "$DATA_ROOT/models" "$DATA_ROOT/auditions"
"$EXAMPLE" job "$DATA_ROOT/models" "$DATA_ROOT/recordings"
```

Check the printed WAV paths for a 48 kHz greeting and two distinct takes. The recording directory also contains a schema 1 manifest. Return to the repository root for other checks.

For a published version, build [the standalone Swift tutorial](Docs/Swift/GettingStarted.md) in a fresh directory. Confirm that the dependency resolved to the intended release and try [the recording example](Docs/Swift/RecordingJobs.md) after adding the second library product. The [app deployment checks](Docs/Swift/Deployment.md#verify-the-exported-build) also apply when testing without a checkout.

## Compatibility

- Before 1.0 the Swift API, CLI, MCP, configuration and stored formats may change across minor releases. Record breaking changes in the [changelog](CHANGELOG.md). Prefer removing ambiguous interfaces over adding aliases, deprecation periods or migration tools.
- Preserve compatibility with supported upstream checkpoints, tokenizers and LoRA exports. Check numerical agreement with PyTorch, conditioning rules, batch ordering, cancellation and recovery whenever the affected code changes.
- The root lockfile pins development builds. Direct dependencies accept patch releases in their tested minor lines. Check the external consumer when changing ranges. Update the lockfile only for intentional dependency or manifest changes.
- Refuse incompatible [job data](Docs/Reference/RecordingJobs.md#versioning-and-recovery) safely. A change in format must never silently reinterpret a pending job.

### Roadmap

| Version | Focus |
|---|---|
| 0.5 | RF, MeanFlow and PDD |
| 0.6 | v4.1 and v5 in a single service, shared model profiles |
| 0.7 | Upstream feature coverage and conditioning inputs |
| 0.8 | Performance, quantization and resource management |
| 0.9 | Consolidate public interfaces and remove experimental designs |
| 1.0 | Establish the compatibility policy |

These milestones can change. Revisit the abstractions as each model or feature lands.

## Package a release

Use [Package macOS arm64](.github/workflows/package.yml) on a reviewed commit. It runs on demand and on version tags. The tag must match `v` followed by the runtime version. The workflow produces a tarball and SHA-256 file. It has read-only repository access and leaves publication to a maintainer.

Verify the extracted archive on an Apple Silicon Mac, including the public Swift package dependency, local synthesis and MCP clients. Synthesize through a symlink outside the extraction directory as well. This exercises the archive's relative `mlx.metallib` link. Publish the tested artifact with the source tag, signature status and release notes. Model files stay outside the command archive. After publication, update the [Homebrew formula](https://github.com/Wybxc/homebrew-tap/blob/main/Formula/irodorikit.rb) with the release URL and SHA-256 of the published archive. Verify both linked commands and a real render from a fresh installation.

## Submit a change

When a user-visible option or protocol field changes, update the relevant [guide](Docs/README.md) and its example. Keep the shared behavior in the reference pages. The [end-to-end check](Tests/EndToEnd/smoke.py) uses the same [cast](Examples/speakers.json), [round](Examples/round.jsonl) and [batch](Examples/batch.json) as the guides. Use these inputs when checking an adapter change.

Describe the user-visible change and the verification performed. Include macOS, chip, Xcode, model revision, decoder and precision where relevant. Use a minimal original transcript and redact local paths. Keep private recordings, voice adapters, checkpoints and raw logs out of Git. Retain upstream notices when adapting inherited code. See [NOTICE](NOTICE) and [LICENSE](LICENSE).
