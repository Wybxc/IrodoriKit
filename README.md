# IrodoriKit

Local Japanese speech synthesis for Apple Silicon. This standalone Swift project targets [Irodori TTS v5 Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small), its [FP16 conversion](https://huggingface.co/mlx-community/Irodori-TTS-v5-Small-fp16), and compatible PEFT LoRA adapters.

## Capabilities

- Load local 40-step rectified flow checkpoints and reuse the model across requests.
- Switch between the base and named LoRAs without accumulating deltas.
- Record versioned takes with one shared CLI and MCP job service. [Start a round, recover work or select takes](Docs/Jobs.md).
- Use a dedicated stdio server or share one engine across clients on a same-user Unix socket.
- Keep weights, reference recordings and generated audio outside version control.

The FP16 checkpoint uses FP16 DiT projections with FP32 normalization statistics, guidance and flow updates. The original FP32 checkpoint keeps its precision. The CLI, benchmark and MCP server default to `MLX_ENABLE_TF32=0` and honor an explicit override. For equivalent behavior when embedding the Swift library, set that environment variable before initializing MLX. The library leaves application-wide settings alone.

The numerical implementation builds on [mlx-audio-swift at 696723e](https://github.com/Wybxc/mlx-audio-swift/tree/696723e70cf37f7f18c7cec796c6b05f6ccd03c9). The MLX implementation is MIT licensed. The Core ML decoder code is adapted from [Corvelis](https://github.com/Corvelis/irodori-tts-coreml) under Apache 2.0. See [NOTICE](NOTICE). Check each model and adapter license separately. Use voices only with permission.

Use the [implementation comparison](Docs/Comparison.md) for checkpoint differences, timings and numerical agreement with the original MLX port.

## Automatic scheduling

`auto` is the default in Swift, the CLI and the MCP server. Each batch chooses a schedule immediately from its size and decoder. It never waits for another call.

| Decoder | One item | Two or more items |
|---|---|---|
| Standard · 48 kHz | Serial | Pipeline |
| Fast · 24 kHz | Serial | Serial |

To override the rule, pass `--mode serial` or `--mode pipeline` to the CLI or server, or use `mode: .serial` or `mode: .pipeline` in Swift. Explicit modes always take precedence. The result's `mode` is the schedule actually used. A forced single-item pipeline has no adjacent utterance to overlap.

Use one batch for related lines. Separate calls to `irodori_speak` do not automatically form a batch. The Swift callback receives one complete utterance at a time. Synchronous CLI and MCP batches return after all items finish. Jobs publish each complete WAV as soon as it is ready.

In the [paired M4 and M5 Pro measurements](Docs/Performance.md), two ready four-second lines already reduced total time with the standard decoder. The first waveform could arrive later. If the next line is still being written, start the current line immediately.

## Local assets

Download only the components you need with Python 3 and curl. This developer script verifies new files once. Pass `--verify` to recheck existing files. The Swift runtime only opens local assets. It never executes model code. Keep local user recordings and adapters in the ignored `local/` directory.

```sh
python3 Scripts/fetch.py fp16 standard
# Optional full precision, lightweight decoder and reference encoder
python3 Scripts/fetch.py fp32 fast reference
```

The MLX sampler always feeds a Core ML decoder. The standard path uses the [48 kHz codec graphs](https://huggingface.co/AILogDev/Irodori-TTS-v5-Small-MF-CoreML/tree/v0.1.0/fp16) shared across the v5 family. Only the codec components are downloaded from that package. The optional [24 kHz Fast Decoder](https://huggingface.co/AILogDev/Semantic-DACVAE-Japanese-32dim-Fast-Decoder-CoreML/tree/v0.1.0) trades audio bandwidth for lower decoding cost.

Core ML reported an ANE compilation error for the Fast Decoder during tests on both M4 and M5 Pro. It still returned complete audio. Actual ANE execution of this decoder is unconfirmed. The commands route framework diagnostics to stderr so that JSON on stdout remains readable.

## CLI

Build on Apple Silicon with macOS 15+, Xcode supporting Swift 6.3+, and its Metal toolchain.

```sh
Scripts/build.sh
BIN=.build/xcode/Build/Products/Release
"$BIN/irodori" speak --text 'おはようございます。' --seed 42
"$BIN/irodori" batch --input Examples/batch.json
"$BIN/irodori" speak --precision fp32 --decoder fast --text 'また明日。' \
    --adapter role=local/role --lora role --reference speaker=local/speaker.wav --ref speaker
```

Keep the adjacent MLX resource bundle with the executables. `speak` and `batch` print a JSON manifest containing `files`, elapsed time, and real-time factor (elapsed seconds divided by audio seconds). Each invocation writes 16-bit mono WAV files into a new directory under `--output` (default `artifacts`). File names come from array positions. Use `--input -` to pipe a JSON array or JSON Lines through stdin. Use `--model DIR` and `--codec DIR` to open existing local layouts directly.

For a full round use `run`. This example streams the receipt, one event per take and the final summary. Use `--format json` to keep only the summary.

```sh
"$BIN/irodori" run --speakers Examples/speakers.json --input Examples/round.jsonl --request-id demo-01
```

| Request field | Meaning |
|---|---|
| `text` | Required Japanese text, optional style tags |
| `id` | Caller label preserved in the response |
| `line_id`, `take_id` | Script position and candidate, unique as a pair within a job |
| `speaker` | Profile in `--speakers FILE` with optional defaults for the fields below |
| `reading` | Optional spoken form in place of `text`, which stays in the job snapshot |
| `adapter` | Alias registered with `--adapter NAME=DIR`. Omit to restore the base |
| `reference` | Alias registered with `--reference NAME=FILE`. Requires `models/reference` and a consented 48 kHz mono/stereo recording up to 30 s |
| `voice` | Voice description, mutually exclusive with `reference` |
| `style` | Delivery description |
| `seconds` | Optional fixed 0.5–60 s duration. Otherwise v5 predicts duration |
| `seed` | Integer, default 0 |

A PEFT directory contains `adapter_config.json` and `adapter_model.safetensors`. Plain LoRA linear A/B pairs use `alpha/r` scaling. A complete `duration_predictor` under `modules_to_save` is also supported. Merges use FP32 accumulation and cast back to the checkpoint dtype. The engine retains original handles and never adds a second adapter on top of an active delta. DoRA, rsLoRA, per-layer ranks and quantized base weights are outside this release.

## Local MCP server

Use [Examples/mcp.json](Examples/mcp.json) with absolute paths. The server uses the official Swift MCP SDK over stdio. No network listener, cloud credentials or model downloads are needed. Register adapters and recordings as startup flags. The client can select aliases and receives local paths, with no client-controlled destination. Keep access to those directories local to trusted clients.

| Tool | Arguments | Result |
|---|---|---|
| `irodori_info` | `{}` | Registered speakers and aliases, engine state, precision, limits and queue |
| `irodori_speak` | One request, e.g. `{"text":"こんにちは。","seed":42}` | Manifest with one WAV |
| `irodori_batch` | `{"items":[{"text":"おはよう。"},{"text":"また明日。"}]}` | Manifest with 1–32 ordered WAVs |
| `irodori_submit` | `{"request_id":"scene-01","items":[{"line_id":"01","text":"おはよう。"}]}` | Durable receipt for up to 4,096 takes. Also accepts a named `plan` or `retry_of` |
| `irodori_status` | `{"job_id":"…","after":0,"limit":8,"wait_ms":5000}` | New events, counts and next cursor |
| `irodori_cancel` | `{"job_id":"…"}` | Stop remaining work and retain committed audio |

The engine loads lazily. The short tools run one synthesis call at a time. Their timings exclude initial model loading and include waveform encoding and writes. Jobs use a bounded FIFO and retain per-item failures, with full timings beside each clip. Direct stdio pauses unfinished jobs at EOF and recovers them on restart.

For a shared foreground service, run the following command and use [Examples/mcp-shared.json](Examples/mcp-shared.json) with the same absolute socket path. The CLI can connect directly with `--connect`. Closing a client leaves the queue running. The idle timeout below releases the engine after five idle minutes. It defaults to disabled.

```sh
"$BIN/irodori-mcp" --listen "$TMPDIR/irodori.sock" --plans Examples \
    --speakers Examples/speakers.json --idle-seconds 300
```

See [Recording jobs and local sessions](Docs/Jobs.md) for JSONL plans, incremental consumption, CLI controls, task negotiation, adapter grouping, retries, pickup recordings and `picks.json`. [Session measurements](Docs/Sessions.md) compare process restarts, warm reuse, idle memory and tool result sizes.

`irodori_info.mode` reports the server's configured default. The optional top-level `mode` on `irodori_batch` or `irodori_submit` overrides it for one call. Omit the field to inherit the server setting, or send `"auto"` to apply the automatic rule even when the server was started with a forced mode.

```json
{"mode":"serial","items":[{"text":"おはよう。"},{"text":"また明日。"}]}
```

## Swift

The package targets macOS 15+ on Apple Silicon. Use Xcode with Swift 6.3+ and the Metal toolchain. Apply `Config/MLX.xcconfig` to builds for precise Metal arithmetic.

```swift
import Foundation
import IrodoriKit

let models = URL(fileURLWithPath: "models")
let engine = try await IrodoriEngine(.init(
    model: models.appending(path: "fp16"),
    codec: models.appending(path: "standard"),
    adapters: ["role": URL(fileURLWithPath: "local/role")]))
let lines: [SpeechRequest] = [
    .init(text: "おはようございます。", id: "one", voice: "明るい女性の声。", seed: 42),
    .init(text: "また明日。", id: "two", style: "穏やかに", adapter: "role", seed: 43)
]
let schedule = try await engine.batch(lines) { index, speech in
    try speech.wav().write(to: URL(fileURLWithPath: "line-\(index).wav"), options: .withoutOverwriting)
}
print(schedule.rawValue)
```

Use `try await engine.synthesize(request)` for one item. A batch emits one complete utterance per callback, in input order. Serial and pipelined modes use the same MLX sampler and Core ML codec. Pipeline mode prepares input i+1 while sampling i and decoding i-1. It bounds lookahead to one and waits for the previous sink before advancing. A thrown error stops the batch. Already delivered items belong to the caller.

## Development

```sh
Scripts/build.sh test
# Optional local integration tests
TEST_RUNNER_IRODORI_MODELS="$PWD/models" TEST_RUNNER_IRODORI_LORA="$PWD/local/role" Scripts/build.sh test
python3 Scripts/mcp_smoke.py .build/xcode/Build/Products/Release/irodori-mcp
python3 Scripts/jobs_smoke.py .build/xcode/Build/Products/Release
```

The tests default to FP16 and standard audio. Override with `TEST_RUNNER_IRODORI_PRECISION=fp32` or `TEST_RUNNER_IRODORI_DECODER=fast`. The first smoke test covers the three synchronous tools. The second covers job recovery, native Tasks, multiple sessions, CLI access, cancellation and idle reload with local assets. It accepts `--decoder fast` and `--count 12` for a shorter run. Supply `--lora local/role` to test restoring an unavailable adapter and retrying only its failed line. None of these scripts are invoked by the runtime.

The [benchmark guide](Benchmarks/README.md) covers batch size, stage timings, Core ML placement and power measurements. For the schedule benchmark, build `Scripts/build.sh irodori-bench`. The benchmark alternates serial-first and pipeline-first pairs. It excludes the initial warm-up from the summary. The developer script below uses [macmon](https://github.com/vladkens/macmon) to sample **system-wide** power. Run from the repository root with other compute workloads idle.

```sh
Scripts/measure.sh artifacts/run --precision fp16 --decoder standard --pairs 6
# Or record timings alone
.build/xcode/Build/Products/Release/irodori-bench --precision fp16 --decoder fast > timings.jsonl
python3 Scripts/analyze.py timings.jsonl
```
