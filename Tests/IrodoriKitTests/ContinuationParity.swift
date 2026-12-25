import Foundation
import MLX
import Testing
@testable import IrodoriKit

/// Export identical inputs for the upstream comparison in Tests/EndToEnd/continuation_parity.py.
@Test(.enabled(if: ProcessInfo.processInfo.environment["IRODORI_PARITY"] != nil))
func exportContinuationFixtures() async throws {
    let path = try #require(ProcessInfo.processInfo.environment["IRODORI_PARITY"])
    let root = URL(fileURLWithPath: path)
    let file = root.appending(path: "synthetic.speaker.safetensors")
    let speaker = MLXArray((0..<(16 * 768)).map { cos(Float($0) * 0.03) }).reshaped(16, 768)
    try MLX.save(arrays: ["speaker_embedding": speaker], url: file)
    for name in ["2step", "4step", "MF"] {
        let options = EngineOptions(model: root.appending(path: name + ".safetensors"), codec: root)
        let network = try IrodoriTTSModel.load(options)
        let cfg = network.config
        let tokenizers = try loadTokenizers(root.appending(path: "tokenizer"), config: cfg)
        let front = Frontend(tokenizers: tokenizers, config: cfg, options: options)
        let prepared = try await front.prepare(.init(text: "こんにちは。次の朝。"))
        let embedding = try speakerEmbedding(file, width: 768, dtype: .float32)
        var conditions = network.conditionsFor(prepared, speaker: embedding)
        let width = cfg.codec.latentDimension
        let history = MLXArray((0..<(103 * width)).map { sin(Float($0) * 0.1) }).reshaped(1, 103, width)
        try conditions.addPrefix(history, model: network.model)
        let batch = SamplingBatch([conditions], lengths: [48])
        var execution = SamplingExecution(requestedRows: 1, actualRows: 1)
        let output = try network.sampleLatents(batch, seeds: [123], execution: &execution)
        let prefix = try #require(conditions.prefix)
        try MLX.save(arrays: [
            "x": batch.noise(seeds: [123], channels: width), "text": conditions.text,
            "speaker": embedding, "history": history, "prefix": prefix, "output": output
        ], url: root.appending(path: name + "-probe.safetensors"))
    }
}
