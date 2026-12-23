# Contributing to IrodoriKit

Start with [the architecture](Docs/Architecture.md). This package targets v5 Small inference on Apple Silicon. Keep model acquisition and research-only probes external. Keep role resolution and job persistence in `IrodoriJobs` so all clients use the same behavior.

## Build

Use macOS 15 or newer on Apple Silicon, Xcode with Swift 6.3 or later and the Metal Toolchain. From the repository root, run the following command.

```sh
xcodebuild build -scheme IrodoriKit-Package -configuration Release \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath .build/xcode \
  -xcconfig Config/MLX.xcconfig CODE_SIGNING_ALLOWED=NO
```

The commands and resource bundles appear in `.build/xcode/Build/Products/Release`. Keep the bundles beside the executables. Xcode applies [the shared configuration](Config/MLX.xcconfig) across the Swift package graph.

## Check a change

The ordinary checks require no model files. Numerical tests use scoped CPU execution. The job tests inject a deterministic engine. The end-to-end check uses a small local fixture for decoder preparation, a temporary same-user socket and a private stdio process.

```sh
xcodebuild test -scheme IrodoriKit-Package -configuration Release \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath .build/tests \
  -xcconfig Config/MLX.xcconfig -disableAutomaticPackageResolution \
  -parallel-testing-enabled NO CODE_SIGNING_ALLOWED=NO ENABLE_TESTABILITY=YES
python3 Tests/EndToEnd/smoke.py .build/tests/Build/Products/Release
```

[CI](.github/workflows/check.yml) runs these checks and builds the [standalone client](Docs/Swift.md#run-the-example-package) on pushes to main and pull requests. Keep tests focused on externally observable behavior. Prefer a single test of a job invariant in Swift. Keep end-to-end checks for SDK or process boundaries such as progress notifications, cancellation and disconnects.

## Validate real inference

Use [local files](Docs/Models.md) that you have permission to use. The following invocation forwards the root into the Xcode test runner. For adapter changes, also set `TEST_RUNNER_IRODORI_LORA` and optionally `TEST_RUNNER_IRODORI_LORA_B` to absolute PEFT directories with an audible effect on ordinary text.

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

Repeat with `fp32` and `fast` as appropriate. To exercise loading FP32 weights as FP16, use `TEST_RUNNER_IRODORI_PRECISION=fp32` and `TEST_RUNNER_IRODORI_DTYPE=fp16`. The real tests compare PCM and order across schedules, voice restoration, callback failure and reuse after cancellation. The end-to-end client covers actual WAV output and the difference between MCP task cancellation and a shared proxy disconnect.

Before a release, run both Swift example modes. From a clean directory outside the checkout, follow the [first installation](Docs/GettingStarted.md), inspect the resolved paths and test both playback and named WAV export. Verify a long enough clip to exercise the 768-wide graph (at least 2.56 seconds). Compare a direct snapshot with a prepared installation at the same seed. For scheduling or numerical changes, include the relevant [paired benchmark](Benchmarks/README.md) and distinguish timing, waveform agreement and perceived quality. Keep latency thresholds and power assertions out of tests.

## Compatibility

- Until 1.0, keep public Swift interfaces source-compatible within a minor line. Document breaking changes in [the changelog](CHANGELOG.md). The two libraries are public products. Package-scoped interfaces and the internal command adapter are implementation details.
- The root lockfile pins development builds. Direct dependencies accept patch releases in their tested minor lines. Check the external consumer when changing ranges. Update the lockfile only for intentional dependency or manifest changes.
- Preserve CLI and MCP JSON names and meanings within a minor line. Clients should tolerate new fields. Preserve the [job format contract](Docs/Jobs.md#versioning-and-recovery) independently of the binary version. Document migration or recovery for any incompatible schema change.

## Package a release

Use [Package macOS arm64](.github/workflows/package.yml) on a reviewed commit. It runs on demand and on version tags. The tag must match `v` followed by the runtime version. The workflow produces a tarball and SHA-256 file. It has read-only repository access and leaves publication to a maintainer.

Verify the extracted archive on an Apple Silicon Mac, including the public Swift package dependency, local synthesis and MCP clients. Synthesize through a symlink outside the extraction directory as well. This exercises the archive's relative `mlx.metallib` link. Publish the tested artifact with the source tag, signature status and release notes. Model files stay outside the command archive. After publication, update the [Homebrew formula](https://github.com/Wybxc/homebrew-tap/blob/main/Formula/irodorikit.rb) with the release URL and SHA-256 of the published archive. Verify both linked commands and a real render from a fresh installation.

## Pull requests and issue reports

Describe the user-visible change and the verification performed. Include macOS, chip, Xcode, model revision, decoder and precision where relevant. Use a minimal original transcript and redact local paths. Keep private recordings, voice adapters, checkpoints and raw logs out of Git. Retain upstream notices when adapting inherited code. See [NOTICE](NOTICE) and [LICENSE](LICENSE).
