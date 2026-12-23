# Your first Japanese utterance

On an **Apple Silicon Mac running macOS 15 or later**, you can install the commands, prepare one model and play a WAV from any terminal. The default setup uses FP16 weights and a 48 kHz decoder. Allow about 3 GB for the runtime, these assets and the decoder download cache. Leave additional room for recordings and any Homebrew dependencies.

[Already using IrodoriKit?](#existing-installations) Keep your existing files. [Already have a checkpoint?](Models.md#use-an-upstream-checkpoint) Skip the corresponding download.

## Install the commands

With [Homebrew](https://brew.sh/) installed, run the following in Terminal.

```sh
brew install wybxc/tap/irodorikit
irodori --version
```

The [formula](https://github.com/Wybxc/homebrew-tap/blob/main/Formula/irodorikit.rb) installs `irodori`, `irodori-mcp` and the Metal resources they share. These commands require IrodoriKit **0.3.0 or later**. The prebuilt runtime works without Xcode or a Python inference environment.

Prefer a [release archive](#release-archive) or [source build](#build-from-source)? Install the commands that way and continue here.

## Prepare the default assets

IrodoriKit reads local files. The [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) handles the downloads. Review the [model terms](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) and [decoder source](https://huggingface.co/AILogDev/Irodori-TTS-v5-Small-MF-CoreML) before use.

### Download the checkpoint

Install [`hf`](https://formulae.brew.sh/formula/hf) if needed. Copy this block into one shell. It downloads about 2.4 GB to the default `models/fp16` folder, including the matching tokenizer.

```sh
brew install hf
MODELS="${IRODORI_HOME:-$HOME/Library/Application Support/IrodoriKit}/models"
hf download mlx-community/Irodori-TTS-v5-Small-fp16 \
  --revision 9979d5f4ee39f402815b32dd55e334a848c206bb \
  config.json model.safetensors tokenizer/tokenizer.json tokenizer/tokenizer_config.json \
  --local-dir "$MODELS/fp16"
```

`MODELS` is a convenience for the download command. You can close this shell afterwards. By default both executables use `~/Library/Application Support/IrodoriKit`, including when launched from another directory.

### Prepare the decoder

Copy this block as a unit. The download selects about 153 MB of decoder files. The first command captures the local snapshot path. The second creates a self-contained `models/standard` directory with the required graphs and shared weights.

```sh
CODEC_SOURCE="$(hf download AILogDev/Irodori-TTS-v5-Small-MF-CoreML \
  --revision v0.1.0 --include 'fp16/decoder*.mlmodelc/*' --quiet)"
irodori prepare decoder --input "$CODEC_SOURCE"
```

The original snapshot stays unchanged. Preparation writes to a new destination and refuses to overwrite existing files. If that directory already exists, check it with `irodori doctor`. See [other decoders and custom paths](Models.md#audio-decoders) if you need a different setup.

## Speak and listen

```sh
irodori doctor
irodori speak --text 'こんにちは！' --play
```

`doctor` shows the checkpoint, tokenizer, decoder, output location and weight precision. Look for `Required files found`. The first synthesis can take longer while the model loads and Core ML specializes its graphs.

`--play` plays the generated WAV through the Mac's current audio output. The command prints JSON with a path in `files[0].path`, duration and timing. To save a named file in the current directory, choose an unused filename.

```sh
irodori speak --text 'おはようございます。' --out greeting.wav
```

The default WAV is mono, 48 kHz, 16-bit PCM. Audio and jobs stay under `~/Library/Application Support/IrodoriKit/artifacts`. Once the files are in place, synthesis works offline.

For machine-readable diagnostics, run `irodori info`. A complete default setup has an empty `assets.missing` array, no `assets.issue` and `"fp16"` in both `assets.precision` and `precision`. If a step fails, see [troubleshooting](Troubleshooting.md).

## Existing installations

Finish pending jobs with their original runtime before upgrading. [Recovery](Jobs.md#versioning-and-recovery) checks the saved runtime version. Completed files remain readable.

```sh
brew upgrade wybxc/tap/irodorikit
irodori --version
```

If you already used `IRODORI_HOME`, keep it. Neither models nor recordings need to move. Individual paths such as `--model`, `--codec` and `--output` override the defaults. See [path selection](Models.md#file-layout) for details.

Version 0.2 also supported `models/` and `artifacts/` relative to the working directory. To reuse that layout, run the following in the directory that contains those folders. Set the same absolute root in other shells or MCP hosts that need it.

```sh
export IRODORI_HOME="$PWD"
irodori doctor
```

## Next steps

[Audition and batch commands](CLI.md) · [Custom models, LoRA and reference audio](Models.md) · [Recording jobs](Jobs.md) · [Connect an agent](MCP.md) · [Embed the Swift libraries](Swift.md)

## Release archive

Download the macOS arm64 archive and its checksum from [GitHub Releases](https://github.com/Wybxc/IrodoriKit/releases). In the download directory, verify the checksum before extracting the archive.

```sh
shasum -a 256 -c IrodoriKit-0.3.0-macos-arm64.tar.gz.sha256
tar -xzf IrodoriKit-0.3.0-macos-arm64.tar.gz
export PATH="$PWD/IrodoriKit-0.3.0/bin:$PATH"
irodori --version
```

Keep the whole `bin` directory together, including its bundles and the relative `mlx.metallib` link. The Homebrew formula and archive use the same ad hoc signed binaries. They have no Apple notarization. If your system policy blocks execution, consider a source build.

## Build from source

Install Xcode with Swift 6.3 or later and the Metal Toolchain. From a directory where you want to keep the checkout, run the following.

```sh
git clone https://github.com/Wybxc/IrodoriKit.git
cd IrodoriKit
xcodebuild build -scheme IrodoriKit-Package -configuration Release \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath .build/xcode \
  -xcconfig Config/MLX.xcconfig CODE_SIGNING_ALLOWED=NO
export PATH="$PWD/.build/xcode/Build/Products/Release:$PATH"
irodori --version
```

Xcode compiles the MLX Metal shaders with the [shared settings](../Config/MLX.xcconfig). For both manual installations, the `PATH` change above lasts for the current shell. Keep the executable directory on `PATH` in future sessions or call the commands by absolute path. Continue with [model setup](#prepare-the-default-assets).
