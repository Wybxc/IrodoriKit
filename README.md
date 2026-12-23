# IrodoriKit

**Native Irodori-TTS inference for Apple Silicon.**

Run [Irodori-TTS v5 Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) locally on macOS. Use the [CLI](#command-line) to audition a line, embed the [Swift SDK](#swift-sdk) in an app, or give an agent a recording queue through [MCP](#mcp-server). Inference works offline without Python.

- **Native execution.** MLX generates speech latents on the GPU. Core ML decodes them to audio. For multi-line recordings, the engine can overlap preparation, sampling and decoding.
- **Local checkpoints.** Load original exports, MLX FP16 weights and compatible fine-tunes directly. Switch PEFT LoRA adapters between lines without writing a merged checkpoint.
- **Recording jobs.** Define a cast, produce multiple takes, collect finished clips as they arrive and resume interrupted sessions.

## Quick start

Use an Apple Silicon Mac with macOS 15 or later. [Homebrew](https://github.com/Wybxc/homebrew-tap/blob/main/Formula/irodorikit.rb) installs both commands with their Metal resources. The prebuilt commands run without Xcode.

```sh
brew install wybxc/tap/irodorikit
```

For a **first installation**, use the external [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) to fetch the FP16 checkpoint and 48 kHz decoder once. Allow about 3 GB of free space. Already have [local files](Docs/Models.md#use-an-upstream-checkpoint)? Skip the downloads.

```sh
brew install hf
MODELS="${IRODORI_HOME:-$HOME/Library/Application Support/IrodoriKit}/models"
hf download mlx-community/Irodori-TTS-v5-Small-fp16 \
  --revision 9979d5f4ee39f402815b32dd55e334a848c206bb \
  config.json model.safetensors tokenizer/tokenizer.json tokenizer/tokenizer_config.json \
  --local-dir "$MODELS/fp16"

CODEC_SOURCE="$(hf download AILogDev/Irodori-TTS-v5-Small-MF-CoreML \
  --revision v0.1.0 --include 'fp16/decoder*.mlmodelc/*' --quiet)"
irodori prepare decoder --input "$CODEC_SOURCE"
```

Play the first line from any directory. The WAV is saved locally and the command prints its path and timing as JSON.

```sh
irodori speak --text 'こんにちは！' --play
```

Use `irodori doctor` to check the installation. [Getting started](Docs/GettingStarted.md) covers the default paths, [upgrading from 0.2](Docs/GettingStarted.md#existing-installations), the [release archive](Docs/GettingStarted.md#release-archive) and [building from source](Docs/GettingStarted.md#build-from-source).

## Command line

Choose a voice and delivery, then save a named WAV. Use a new filename for each take.

```sh
irodori speak --text '明日、海に行きませんか？' \
  --voice '柔らかく落ち着いた声。' --style '楽しそうに。' --out invitation.wav
```

Provide one JSON object per line for a batch. The result lists WAVs in input order.

```sh
printf '%s\n' '{"text":"おはよう。"}' '{"text":"いい天気ですね。"}' |
  irodori batch --input -
```

With a compatible PEFT directory, register an alias and select it on the same call.

```sh
irodori speak --adapter character=./my-lora --lora character --text '行きましょう。'
```

Use `irodori run` for a recording session. A stable request ID retrieves the same job when you repeat the same submission.

```sh
printf '%s\n' \
  '{"line_id":"1","take_id":"A","text":"おかえり。","seed":42}' \
  '{"line_id":"1","take_id":"B","text":"おかえり。","seed":43}' |
  irodori run --input - --request-id welcome-01
```

[CLI reference](Docs/CLI.md) · [Speakers, retries and clip selection](Docs/Jobs.md)

## Swift SDK

Use `IrodoriKit` for inference and scheduling. Add `IrodoriJobs` for speakers, a persistent queue and take selection. Declare the dependency in `Package.swift`.

```swift
.package(url: "https://github.com/Wybxc/IrodoriKit.git", .upToNextMinor(from: "0.3.0"))
```

The application supplies its own URLs. This example reads the default installation.

```swift
import Foundation
import IrodoriKit

let models = URL.applicationSupportDirectory.appending(path: "IrodoriKit/models")
let engine = try await IrodoriEngine(.init(
    model: models.appending(path: "fp16"),
    codec: models.appending(path: "standard")))
let clip = try await engine.synthesize(.init(text: "おはようございます。"))
try clip.wav().write(to: URL(fileURLWithPath: "hello.wav"), options: .withoutOverwriting)
```

[Swift integration and Metal build settings](Docs/Swift.md) · [Example package](Examples/SwiftClient)

## MCP server

Start `irodori-mcp` over stdio for a private session. To keep one engine warm across clients, run a shared local service over a Unix socket.

| Tool | Use |
|---|---|
| `irodori_info` | Check models, speakers, aliases and queue state |
| `irodori_speak` | Render one line |
| `irodori_batch` | Render up to 32 lines |
| `irodori_submit` | Queue up to 4,096 takes and return a job ID |
| `irodori_status` | Read progress and new results after a cursor |
| `irodori_cancel` | Stop outstanding work and keep completed takes |

[MCP setup](Docs/MCP.md) · [Client configuration](Examples/mcp.json) · [Session measurements](Docs/Sessions.md)

## Model compatibility

| Component | Supported inputs |
|---|---|
| Generator | Original v5 Small FP32, MLX FP16 and compatible full v5 Small rectified-flow exports with the 40-step sampler |
| Voices | Descriptions, reference recordings and compatible PEFT LoRA adapters |
| Line controls | Spoken reading, inline tags, style, duration and seed |
| Decoder | Standard 48 kHz Core ML or Fast 24 kHz Core ML with inverse FFT |

MF and PDD generators need different sampling algorithms. The standard decoder uses only the codec graphs from the MF distribution. See [models and compatibility](Docs/Models.md) for sources, runtime precision and file layouts.

## Performance

A warm M5 Pro rendered [six lines](Benchmarks/workloads/lines.json) totaling **26 seconds of audio in 2.286 seconds** with the 0.2.0 release build, FP16 weights, 40 steps and the standard decoder. That is 11.4× real time (RTF 0.088). The [six-pair benchmark](Docs/Performance.md#release-build-check) excluded model loading and WAV writes. Serial execution averaged 2.839 seconds.

Automatic scheduling pipelines two or more lines with the standard decoder. A single line and the Fast Decoder run serially. Use `--mode serial` or `--mode pipeline` to override the policy.

[Timing and energy](Docs/Performance.md) · [Implementation comparison](Docs/Comparison.md) · [Run benchmarks](Benchmarks/README.md)

## Project

[Architecture](Docs/Architecture.md) · [Troubleshooting](Docs/Troubleshooting.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

Built on [Aratako's Irodori](https://github.com/Aratako/Irodori-TTS), [mlx-audio-swift](https://github.com/Wybxc/mlx-audio-swift/tree/696723e70cf37f7f18c7cec796c6b05f6ccd03c9), [Corvelis's Core ML implementation](https://github.com/Corvelis/irodori-tts-coreml/tree/f888fd0afcb7f0d46a9c585a9e35f7c4e0e03475) and AILogDev's codec graphs.

Original project code and inherited MLX code use the [MIT license](LICENSE). The adapted Core ML codec files retain [Apache 2.0](LICENSES/Apache-2.0.txt). See [NOTICE](NOTICE) for attribution and separate model terms. Use only voices you have permission to use.
