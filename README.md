# IrodoriKit

Native Japanese text-to-speech for Apple Silicon, from one line to a multi-speaker recording session.

Run [Irodori v5 Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) locally in Swift. Design voices with text, use a recording with permission, or switch PEFT LoRA adapters. Generate alternate takes, recover interrupted jobs and hand selected WAVs to an editor. MLX handles sampling and Core ML decodes audio. Inference runs offline without Python.

## Listen

The first three clips use the same sentence and seed. The adapter example uses the same voice caption as the second clip. All voices are synthetic.

| Sample | What to listen for |
|---|---|
| [Default voice](https://raw.githubusercontent.com/Wybxc/IrodoriKit/main/Examples/Audio/default.mp3) | 明日の朝、海まで散歩に行きませんか？ |
| [Voice design](https://raw.githubusercontent.com/Wybxc/IrodoriKit/main/Examples/Audio/voice-design.mp3) | The caption `明るく澄んだ女性の声。` |
| [Caption LoRA](https://raw.githubusercontent.com/Wybxc/IrodoriKit/main/Examples/Audio/lora.mp3) | A small adapter fitted to two text descriptions |
| [Two-speaker dialogue](https://raw.githubusercontent.com/Wybxc/IrodoriKit/main/Examples/Audio/dialogue.mp3) | Three lines, two voices and a return to the first speaker |

[Sample inputs and adapter notes](Examples/Audio/README.md)

## First utterance

On Apple Silicon with macOS 15 or later, install the commands from the [Homebrew tap](https://github.com/Wybxc/homebrew-tap/blob/main/Formula/irodorikit.rb).

```sh
brew install wybxc/tap/irodorikit
```

You can also [download the arm64 archive or build from source](Docs/GettingStarted.md#install-the-commands). [Prepare FP16 and the standard decoder](Docs/GettingStarted.md#prepare-the-default-assets) once with the external `hf` CLI. The [release](https://github.com/Wybxc/IrodoriKit/releases) includes the runtime and its resource bundles. Obtain model files separately.

```sh
export IRODORI_HOME="$HOME/Library/Application Support/IrodoriKit"
irodori info
irodori speak --text 'おはようございます。今日はどこへ行きましょうか。' --seed 42
```

The command prints JSON. Play `files[0].path` with `afplay`. The default decoder produces 48 kHz mono PCM16 WAV files.

## Choose a workflow

| Goal | Start here |
|---|---|
| Audition a voice, control a reading or synthesize a JSONL file | [CLI reference](Docs/CLI.md) |
| Record a cast, compare takes, retry a failed line or resume work | [Recording jobs](Docs/Jobs.md) |
| Add local speech or a recording queue to a native app | [Swift integration](Docs/Swift.md) · [Example package](Examples/SwiftClient) |
| Give an agent access to six tools over stdio or a shared local service | [MCP setup](Docs/MCP.md) |
| Choose original FP32, FP16, LoRA, reference audio or 24 kHz output | [Models and voices](Docs/Models.md) |

Try a small recording session from the repository root. This example uses two named voices and makes two takes of the first line.

```sh
irodori run --speakers Examples/speakers.json --input Examples/round.jsonl \
  --request-id demo-01 --analyze true
```

Each completed clip is available immediately. The final manifest lists the takes in script order. Repeat the same request ID to retrieve the existing job.

## Performance

A warm M5 Pro generated [six lines](Benchmarks/workloads/lines.json) totaling 26 seconds in **2.286 seconds** with FP16, 40 steps and the standard decoder. That is an RTF of **0.088**, about 11.4× real time. In this [six-pair run](Docs/Performance.md#release-build-check), serial execution averaged 2.839 seconds. These measurements exclude model loading and WAV writing.

In paired tests with two four-second lines, pipelining reduced median elapsed time by 4.8% on M4 and 13.0% on M5 Pro. Automatic scheduling uses the pipeline for two or more standard-decoder lines. Single lines and the Fast Decoder run serially. You can override either choice.

[Timing and energy report](Docs/Performance.md) · [Comparison with the MLX and Core ML ports](Docs/Comparison.md) · [MCP session measurements](Docs/Sessions.md) · [Run the benchmarks](Benchmarks/README.md)

## Project

[Architecture](Docs/Architecture.md) · [Troubleshooting](Docs/Troubleshooting.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

Built on [Aratako's Irodori](https://huggingface.co/Aratako/Irodori-TTS-v5-Small), [mlx-audio-swift](https://github.com/Wybxc/mlx-audio-swift/tree/696723e70cf37f7f18c7cec796c6b05f6ccd03c9), [Corvelis's Core ML implementation](https://github.com/Corvelis/irodori-tts-coreml/tree/f888fd0afcb7f0d46a9c585a9e35f7c4e0e03475) and AILogDev's codec graphs.

Original project code and inherited MLX code use the [MIT license](LICENSE). The adapted Core ML codec files retain [Apache 2.0](LICENSES/Apache-2.0.txt). See [NOTICE](NOTICE) for attribution and separate model terms. Use only voices you have permission to use.
