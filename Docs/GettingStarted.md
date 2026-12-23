# Your first Japanese utterance

Use an Apple Silicon Mac running macOS 15 or later. Choose Homebrew, an archive or a source build, then prepare local files once. You can run the commands from any working directory.

## Install the commands

### Homebrew

Install the [formula](https://github.com/Wybxc/homebrew-tap/blob/main/Formula/irodorikit.rb) from the project's third-party tap.

```sh
brew install wybxc/tap/irodorikit
irodori --version
```

The formula checks the release archive's SHA-256 and installs both commands with their matching MLX resources. The archive has ad hoc signatures and no Apple notarization. For MCP clients that need a full path, use the output of `command -v irodori-mcp`. To update, use `brew upgrade wybxc/tap/irodorikit`. Continue with [local assets](#prepare-the-default-assets).

### Release archive

Download the arm64 archive and its checksum from the [GitHub release](https://github.com/Wybxc/IrodoriKit/releases/tag/v0.2.0). In the download directory, run the following commands.

```sh
shasum -a 256 -c IrodoriKit-0.2.0-macos-arm64.tar.gz.sha256
tar -xzf IrodoriKit-0.2.0-macos-arm64.tar.gz
export PATH="$PWD/IrodoriKit-0.2.0/bin:$PATH"
irodori --version
```

Keep the complete directory together, including the bundles beside both executables. The archive is ad hoc signed and has no Apple notarization. If macOS blocks it, use the source build below. The model, voice adapters and recordings are separate.

## Build from source

Install Xcode with Swift 6.3 or later and the Metal Toolchain. Xcode compiles the shaders required by MLX. The release build uses the package's pinned dependency graph and [precision settings](../Config/MLX.xcconfig).

```sh
git clone https://github.com/Wybxc/IrodoriKit.git
cd IrodoriKit
xcodebuild build -scheme IrodoriKit-Package -configuration Release \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath .build/xcode \
  -xcconfig Config/MLX.xcconfig CODE_SIGNING_ALLOWED=NO
export PATH="$PWD/.build/xcode/Build/Products/Release:$PATH"
irodori --version
```

## Prepare the default assets

The [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) is an external tool used only to obtain files. If you already have [compatible local assets](Models.md), set `IRODORI_HOME` or pass `--models DIR` and skip this step. Review the [model card](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) and [codec repository](https://huggingface.co/AILogDev/Irodori-TTS-v5-Small-MF-CoreML) before use.

Use a fresh model directory. The first download is approximately 2.4 GB. The second fetches just the 48 kHz decoder graphs. The 768-wide graph shares its weights with the 128-wide graph, so the final copy is required for longer audio.

```sh
export IRODORI_HOME="$HOME/Library/Application Support/IrodoriKit"
M="$IRODORI_HOME/models"
mkdir -p "$M"

hf download mlx-community/Irodori-TTS-v5-Small-fp16 \
  --revision 9979d5f4ee39f402815b32dd55e334a848c206bb \
  config.json model.safetensors tokenizer/tokenizer.json tokenizer/tokenizer_config.json \
  --local-dir "$M/fp16"

hf download AILogDev/Irodori-TTS-v5-Small-MF-CoreML --revision v0.1.0 \
  --include 'fp16/decoder-stage1.mlmodelc/*' \
  --include 'fp16/decoder_stage_0.mlmodelc/*' \
  --include 'fp16/decoder_stage_2_2d_fixed_w128.mlmodelc/*' \
  --include 'fp16/decoder_stage_2_2d_fixed_w768.mlmodelc/*' \
  --include 'fp16/decoder_stage_3_2d_fixed_w1536.mlmodelc/*' \
  --local-dir "$M/coreml"
ln -s coreml/fp16 "$M/standard"
mkdir -p "$M/standard/decoder_stage_2_2d_fixed_w768.mlmodelc/weights"
cp "$M/standard/decoder_stage_2_2d_fixed_w128.mlmodelc/weights/weight.bin" \
   "$M/standard/decoder_stage_2_2d_fixed_w768.mlmodelc/weights/weight.bin"
```

## Speak and listen

```sh
irodori info
irodori speak --text 'おはようございます。今日はどこへ行きましょうか。' --seed 42
```

In `info`, look for `"missing":[]` and `"precision":"fp16"` inside `assets`. The first synthesis can be slower while Core ML specializes its graphs. Copy the first `files[].path` from the JSON result into `afplay "/path/to/0000.wav"`. With `jq` installed, you can also play a new clip directly.

```sh
afplay "$(irodori speak --text 'また明日。' | jq -r '.files[0].path')"
```

For new shells, keep `IRODORI_HOME` set. Archive and source installations also need the executable directory on `PATH`. Without `IRODORI_HOME` the commands use `models/` and `artifacts/` relative to the current directory. Explicit paths always win.

Next, [design a voice](CLI.md), [record multiple takes](Jobs.md), [connect an agent](MCP.md) or [use the libraries](Swift.md). See [troubleshooting](Troubleshooting.md) for build and model errors.
