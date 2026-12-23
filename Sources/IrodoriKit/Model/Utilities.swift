import Hub
import Tokenizers
import Foundation
import MLX

/// Detect trailing silence in a generated latent (T, D). Mirrors `_find_silence_point`.
func irodoriFindSilencePoint(
    _ latent: MLXArray, windowSize: Int = 20, stdThreshold: Float = 0.05, meanThreshold: Float = 0.1
) -> Int {
    let t = latent.shape[0]
    let d = latent.shape[1]
    guard windowSize > 0 else { return t }
    // Pull to host once. Windows are small and the clip length is bounded.
    let flat = latent.asArray(Float.self)  // row-major (T, D)
    func windowStats(_ start: Int) -> (std: Float, mean: Float) {
        var sum: Float = 0, sumSq: Float = 0
        let count = windowSize * d
        for r in 0..<windowSize {
            let row = start + r
            for c in 0..<d {
                let v = (row < t) ? flat[row * d + c] : 0  // zero-padding past the end
                sum += v
                sumSq += v * v
            }
        }
        let m = sum / Float(count)
        let variance = max(0, sumSq / Float(count) - m * m)
        return (sqrt(variance), m)
    }
    for i in 0..<t {
        let (std, m) = windowStats(i)
        if std < stdThreshold && abs(m) < meanThreshold { return i }
    }
    return t
}

/// Load local JSON in memory. The checkpoint uses Unigram and handles BOS itself.
func loadTokenizer(_ directory: URL) throws -> any Tokenizers.Tokenizer {
    let loader = HubApi.shared
    var options = try loader.configuration(fileURL: directory.appending(path: "tokenizer_config.json")).dictionary(or: [:])
    var data = try loader.configuration(fileURL: directory.appending(path: "tokenizer.json")).dictionary(or: [:])
    options["tokenizer_class"] = "XLMRobertaTokenizer"
    options["model_max_length"] = 4096
    data.removeValue(forKey: "post_processor")
    data.removeValue(forKey: "decoder")
    return try AutoTokenizer.from(tokenizerConfig: Config(options), tokenizerData: Config(data))
}
