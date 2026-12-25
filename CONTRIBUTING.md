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

## Reproduce continuation parity

To exercise automatic splitting, set `TEST_RUNNER_IRODORI_SPLIT_MODEL` to an absolute v5 Small RF FP16 export directory containing `config.json`, `model.safetensors` and `tokenizer/`. Set `TEST_RUNNER_IRODORI_CODEC` to the absolute Standard decoder directory. Run the Xcode test above. The test changes only a temporary copy of the duration window.

For the [v5 FP32 comparison](Docs/Internals/Inference.md#continue-and-split), create a private scratch directory. Link the original v5 Small PDD2, PDD4 and MF checkpoints there as `2step.safetensors`, `4step.safetensors`, `MF.safetensors` and the shared tokenizer as `tokenizer/`. Activate a Python environment with the dependencies of [upstream at 7f0f5ff](https://github.com/Aratako/Irodori-TTS/tree/7f0f5ff6230574677b7cdfe6152fce781a02e3f4). From the IrodoriKit root run the following in a fresh shell.

```sh
export TEST_RUNNER_IRODORI_PARITY=/absolute/path/to/scratch
export TEST_RUNNER_MLX_ENABLE_TF32=0
xcodebuild test -scheme IrodoriKit-Package -configuration Release \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath .build/tests \
  -xcconfig Config/MLX.xcconfig -disableAutomaticPackageResolution \
  -parallel-testing-enabled NO CODE_SIGNING_ALLOWED=NO ENABLE_TESTABILITY=YES
PYTHONPATH=/absolute/path/to/Irodori-TTS python Tests/EndToEnd/continuation_parity.py "$TEST_RUNNER_IRODORI_PARITY"
```

The Swift test writes a synthetic embedding and three probe files into the scratch directory. The Python check uses the same encoded text, embedding, history and noise. Both prefix and final latent relative L2 errors must be below 0.001 for each checkpoint.

## Check the Swift client

The [example package](Examples/SwiftClient) depends on the working tree through its own manifest. This catches integration issues outside the library's test target. Start in the repository root. The build needs no model files.

```sh
cd Examples/SwiftClient
xcodebuild build -scheme IrodoriExample -configuration Release \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath .build/xcode \
  -xcconfig ../../Config/MLX.xcconfig CODE_SIGNING_ALLOWED=NO
```

From `Examples/SwiftClient`, pass a local model and a [standalone decoder](Docs/Models/Setup.md#get-the-standard-decoder). Omit the last argument only when the host app bundles the Decoder folder.

```sh
EXAMPLE=.build/xcode/Build/Products/Release/IrodoriExample
DATA_ROOT="${IRODORI_HOME:-$HOME/Library/Application Support/IrodoriKit}"
"$EXAMPLE" speak "$DATA_ROOT/models/fp16" "$DATA_ROOT/auditions" "$DATA_ROOT/assets/decoder"
"$EXAMPLE" job "$DATA_ROOT/models/fp16" "$DATA_ROOT/recordings" "$DATA_ROOT/assets/decoder"
```

Check the printed WAV paths for a 48 kHz greeting and two distinct takes. The recording directory also contains a schema 1 manifest. Return to the repository root for other checks.

For a published version, build [the standalone Swift tutorial](Docs/Swift/GettingStarted.md) in a fresh directory. Confirm that the dependency resolved to the intended release and try [the recording example](Docs/Swift/RecordingJobs.md) after adding the second library product. The [app deployment checks](Docs/Swift/Deployment.md#verify-the-exported-build) also apply when testing without a checkout.

## Publish an independent decoder

Only maintainers need Xcode, uv and coremltools for conversion. Start with the [pinned upstream snapshot](https://huggingface.co/AILogDev/Irodori-TTS-v5-Small-MF-CoreML/tree/4dfcd5888e17ae8158e746dd6441a4103da42e63). Stage in a new directory outside this checkout. Copy the approved model card, modified-file NOTICE and licenses from the [asset repository](https://huggingface.co/wybxc/IrodoriKit-DACVAE-CoreML/tree/v1.0.0) and review each against the source revision.

```sh
SOURCE="$(hf download AILogDev/Irodori-TTS-v5-Small-MF-CoreML \
  --revision 4dfcd5888e17ae8158e746dd6441a4103da42e63 --include 'fp16/decoder*.mlmodelc/*' --quiet)"
uv run Examples/optimize_decoder.py --input "$SOURCE" --output "$STAGE/standard"
swiftc -O -package-name IrodoriKit Sources/IrodoriKit/{Error,Codec/{CodecSpec,CodecAssets,CoreML,StandardDecoder}}.swift \
  Tests/EndToEnd/DecoderProbe.swift -o "$STAGE/../decoder-probe"
"$STAGE/../decoder-probe" "$STAGE"
uv run --python 3.12 Examples/archive_decoder.py "$STAGE" --version "$VERSION" \
  --converter "$(git log -1 --format=%H -- Examples/optimize_decoder.py)" --tested "$DEVICE_AND_OS"
```

Set `STAGE`, an independent semantic `VERSION` without a leading v, and `DEVICE_AND_OS` before running. Repeat `--tested` for verified targets. Run on the compilation host. The package command creates the file hashes, manifest, archive and sidecar from one graph tree. Compare output against the source over short, long and multi-window inputs, then review the [benchmark](Docs/Performance/Decoder.md). Never commit graphs to GitHub.

Upload the reviewed tree as a Hugging Face candidate. Run [the macOS 15 check](.github/workflows/decoder.yml) with the complete candidate commit and archive digest, and verify physical devices. Update the tested environments, repackage and confirm the graph fingerprint is unchanged. Verify the public download, then tag the final Hugging Face commit `v$VERSION`. Never move an existing tag. Update [the software pin](Config/Decoder.json) and [tap resource](https://github.com/Wybxc/homebrew-tap) together. The package workflow accepts a tap commit for a temporary install, formula revision upgrade and removal test. Publish the software and switch the stable tap only after both archives pass.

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
| 0.7 | Codec identity, voice sources, continuation and long text |
| 0.8 | Long-form delivery and identity for embeddings and reference encoders |
| 0.9 | Performance, quantization and resource management |
| 0.10 | Consolidate public interfaces and remove experimental designs |
| 1.0 | Establish the compatibility policy |

These milestones can change. Revisit the abstractions as each model or feature lands.

## Package a release

Use [Package macOS arm64](.github/workflows/package.yml) on a reviewed commit. It runs on demand and on version tags. The tag must match `v` followed by the runtime version. The workflow produces a tarball and SHA-256 file. It has read-only repository access and leaves publication to a maintainer.

Verify the extracted archive on an Apple Silicon Mac, including the public Swift package dependency, local synthesis and MCP clients. Synthesize through a symlink outside the extraction directory as well. This exercises the archive's relative `mlx.metallib` link. Publish the tested artifact with the source tag, signature status and release notes. Keep generation checkpoints out of both archives. Verify the full archive has the pinned decoder and the runtime-only archive works with an explicit decoder. After publication, update the [Homebrew formula](https://github.com/Wybxc/homebrew-tap/blob/main/Formula/irodorikit.rb) with the release URL and SHA-256 of the published archive. Verify both linked commands and a real render from a fresh installation.

## Submit a change

When a user-visible option or protocol field changes, update the relevant [guide](Docs/README.md) and its example. Keep the shared behavior in the reference pages. The [end-to-end check](Tests/EndToEnd/smoke.py) uses the same [cast](Examples/speakers.json), [round](Examples/round.jsonl) and [batch](Examples/batch.json) as the guides. Use these inputs when checking an adapter change.

Describe the user-visible change and the verification performed. Include macOS, chip, Xcode, model revision, decoder and precision where relevant. Use a minimal original transcript and redact local paths. Keep private recordings, voice adapters, checkpoints and raw logs out of Git. Retain upstream notices when adapting inherited code. See [NOTICE](NOTICE) and [LICENSE](LICENSE).

For changes to standard decoder graphs or GPU splitting, run the [optional numerical regression check](Benchmarks/README.md#check-decoder-changes) with local assets.
