# IrodoriKit

Local Japanese speech synthesis for Apple Silicon. This standalone Swift project targets [Irodori TTS v5 Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small), its [FP16 conversion](https://huggingface.co/mlx-community/Irodori-TTS-v5-Small-fp16), and compatible PEFT LoRA adapters.

## First milestone

- Load local 40-step rectified flow checkpoints and reuse the model across requests.
- Switch between the base and named LoRAs without accumulating deltas.
- Share one request format across Swift, a batch CLI, and a local stdio MCP server.
- Keep weights, reference recordings and generated audio outside version control.

The numerical implementation builds on [mlx-audio-swift at 696723e](https://github.com/Wybxc/mlx-audio-swift/tree/696723e70cf37f7f18c7cec796c6b05f6ccd03c9). See [LICENSE](LICENSE) for the MIT terms. Check each model and adapter license separately. Use voices only with permission.

## Local assets

Download only the components you need with Python 3 and curl. The script verifies SHA256 for downloaded and existing files. It never executes model code. Keep local user recordings and adapters in the ignored `local/` directory.

```sh
python3 Scripts/fetch.py fp16 standard
# Optional full precision, lightweight decoder and reference encoder
python3 Scripts/fetch.py fp32 fast reference
```

The MLX sampler always feeds a Core ML decoder. The standard path uses the [48 kHz codec graphs](https://huggingface.co/AILogDev/Irodori-TTS-v5-Small-MF-CoreML/tree/v0.1.0/fp16) shared across the v5 family. Only the codec components are downloaded from that package. The optional [24 kHz Fast Decoder](https://huggingface.co/AILogDev/Semantic-DACVAE-Japanese-32dim-Fast-Decoder-CoreML/tree/v0.1.0) trades audio bandwidth for lower decoding cost.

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
try await engine.batch(lines, mode: .pipeline) { index, speech in
    try speech.wav().write(to: URL(fileURLWithPath: "line-\(index).wav"), options: .withoutOverwriting)
}
```

Use `try await engine.synthesize(request)` for one item. A batch emits one complete utterance per callback, in input order. Serial and pipelined modes use the same MLX sampler and Core ML codec. Pipeline mode prepares input i+1 while sampling i and decoding i-1. It bounds lookahead to one and waits for the previous sink before advancing. A thrown error stops the batch. Already delivered items belong to the caller.
