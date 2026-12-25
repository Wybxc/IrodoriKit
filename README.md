# IrodoriKit

**Native Japanese speech synthesis for Apple Silicon, from a single line to a complete recording session.**

**Development branch** · [Speaker Inversion and multiple recordings](Docs/Reference/Voices.md#choose-a-speaker-source), [v5 continuation and long text](Docs/Reference/SpeechRequests.md#continue-a-recording) require a [source build](CONTRIBUTING.md#build). For the Homebrew release see [v0.6.0](https://github.com/Wybxc/IrodoriKit/tree/v0.6.0).

Run [Irodori-TTS v5 Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) locally on macOS 15 or later. MLX samples speech on the GPU and Core ML decodes the audio. Inference works offline without Python.

[Irodori v4.1 Small](Docs/Models/Setup.md#run-v41-small) also runs locally with RF, MeanFlow, PDD4 or PDD2, in original precision or FP16.

| Start here | What you can do |
|---|---|
| [Command line](Docs/CLI/GettingStarted.md) | Hear a line, direct a voice, save WAVs and select takes for a dialogue. |
| [MCP server](Docs/MCP/GettingStarted.md) | Give an agent local tools to audition voices, queue a script and collect finished recordings. |
| [Swift SDK](Docs/Swift/GettingStarted.md) | Embed the engine in your app. Add a persistent recording queue when you need one. |

**[Documentation](Docs/README.md)** · [Model compatibility](Docs/Models/Compatibility.md) · [Performance](Docs/Performance/README.md) · [Releases](https://github.com/Wybxc/IrodoriKit/releases)

## Command line

Install both commands and their Metal resources with [Homebrew](https://github.com/Wybxc/homebrew-tap/blob/main/Formula/irodorikit.rb). The prebuilt commands run without Xcode.

```sh
brew install wybxc/tap/irodorikit
```

**Decoder availability.** The 0.6 Homebrew formula and full archive include the [standard 48 kHz decoder](https://huggingface.co/wybxc/IrodoriKit-DACVAE-CoreML). Source builds and runtime-only downloads can use the same standalone asset.

Choose a [checkpoint and tokenizer](Docs/Models/Setup.md#get-the-fp16-model-and-tokenizer). The following downloads the FP16 speech model without Python or the Hugging Face CLI. Review the [upstream terms](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) before use.

```sh
MODEL="${IRODORI_HOME:-$HOME/Library/Application Support/IrodoriKit}/models/fp16"
BASE=https://huggingface.co/mlx-community/Irodori-TTS-v5-Small-fp16/resolve/9979d5f4ee39f402815b32dd55e334a848c206bb
mkdir -p "$MODEL/tokenizer"
for file in config.json model.safetensors tokenizer/tokenizer.json tokenizer/tokenizer_config.json; do
  curl -fL --retry 3 "$BASE/$file" -o "$MODEL/$file" || break
done
```

Listen to the greeting. The command saves a WAV and prints its path in `files[0].path`.

```sh
irodori speak --text 'こんにちは！' --play
```

Use `irodori doctor` to check local files. For a dialogue, [record the host and guest](Docs/CLI/Recording.md), replace one performance and keep the original takes.

[Voice and pronunciation controls](Docs/CLI/Synthesis.md) · [Command reference](Docs/CLI/Reference.md) · [Upgrade from 0.3.x](Docs/CLI/Installation.md#upgrade-the-commands) · [Release archive](Docs/CLI/Installation.md#release-archive)

## MCP server

[Install and connect](Docs/MCP/GettingStarted.md) with a local stdio client. For clients that accept `mcpServers`, the default Apple Silicon Homebrew configuration is below.

```json
{
  "mcpServers": {
    "irodori": {
      "command": "/opt/homebrew/bin/irodori-mcp"
    }
  }
}
```

Ask the agent to audition one line with `irodori_speak`. For a script, `irodori_submit` queues up to 4,096 takes and `irodori_status` delivers ready clips as the job progresses. A [shared service](Docs/MCP/SharedService.md) can keep the engine warm across client restarts.

[Register a local checkpoint](Docs/MCP/Models.md) with `irodori_register_model`, even while another client records. Pass its `model_id` to the next line or job. The service loads weights on demand. Agents can read the selected model's delivery guide before directing dialogue, pacing a phrase or generating a wordless reaction.

[Direct speech and vocal sounds](Docs/MCP/Delivery.md) · [Agent workflows](Docs/MCP/Workflows.md) · [Tools and protocol](Docs/MCP/Reference.md)

## Swift SDK

Add the library with Swift Package Manager. Your app supplies the model and decoder URLs.

```swift
.package(url: "https://github.com/Wybxc/IrodoriKit.git", .upToNextMinor(from: "0.6.0"))
```

```swift
import IrodoriKit

let engine = try await IrodoriEngine(.init(model: modelURL, codec: codecURL))
let speech = try await engine.synthesize(.init(text: "こんにちは。", seed: 42))
```

Use `speech.samples` in your app or export `speech.wav()`. Add [IrodoriJobs](Docs/Swift/RecordingJobs.md) for cast profiles, recoverable work and selections across rounds.

[Build a minimal app](Docs/Swift/GettingStarted.md) · [Inference API](Docs/Swift/Inference.md) · [Deployment](Docs/Swift/Deployment.md) · [Example package](Examples/SwiftClient)

## Models and voices

Load the original FP32 checkpoint, the MLX FP16 version or a compatible [v5 Small fine-tune](Docs/Models/CustomModels.md) directly. Use a voice description or a reference recording and switch [PEFT LoRA adapters](Docs/Reference/Voices.md) between lines. Choose a 48 kHz standard or 24 kHz fast decoder.

You can also [run PDD4, PDD2 or MeanFlow](Docs/Models/Setup.md#run-a-distilled-model). IrodoriKit detects the sampler from the weights. For existing LoRAs, start with PDD4 and [compare the voice](Docs/Performance/Distilled.md) on your own lines. MeanFlow accepts reference audio and style but rejects voice descriptions.

## Performance

[Optimize the 48 kHz decoder and choose a GPU share](Docs/Performance/Decoder.md) for M4 or M5 Pro. GPU decoding defaults to off.

A warm M5 Pro rendered **26 seconds of audio in 2.286 seconds** with the v0.2.0 Release build, FP16 weights, 40 steps and the standard decoder. That is 11.4× real time. Serial execution averaged 2.839 seconds. The [six paired trials](Docs/Performance/Pipeline.md#release-build-check) exclude model loading and WAV writes.

[Single-clip latency and throughput](Docs/Performance/README.md) · [Implementation comparison](Docs/Performance/Comparison.md) · [Reproduce the measurements](Benchmarks/README.md)

## Project

[Architecture](Docs/Internals/Architecture.md) · [Build from source](CONTRIBUTING.md#build) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

Built on [Aratako's Irodori](https://github.com/Aratako/Irodori-TTS), [mlx-audio-swift](https://github.com/Wybxc/mlx-audio-swift/tree/696723e70cf37f7f18c7cec796c6b05f6ccd03c9), [Corvelis's Core ML implementation](https://github.com/Corvelis/irodori-tts-coreml/tree/f888fd0afcb7f0d46a9c585a9e35f7c4e0e03475) and AILogDev's codec graphs.

Original project code and inherited MLX code use the [MIT license](LICENSE). The adapted Core ML codec files retain [Apache 2.0](LICENSES/Apache-2.0.txt). See [NOTICE](NOTICE) for attribution and separate model terms. Use only voices you have permission to use.
