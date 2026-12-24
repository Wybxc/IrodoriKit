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
struct LocalTokenizers: Sendable {
    let text, caption: any Tokenizers.Tokenizer
    let forcedIDs: [String: [Int32]]
}

func loadTokenizers(_ directory: URL, config: IrodoriTTSConfig) throws -> LocalTokenizers {
    let loader = HubApi.shared
    var options = try loader.configuration(fileURL: directory.appending(path: "tokenizer_config.json")).dictionary(or: [:])
    var data = try loader.configuration(fileURL: directory.appending(path: "tokenizer.json")).dictionary(or: [:])
    options["tokenizer_class"] = "XLMRobertaTokenizer"
    options["model_max_length"] = 4096
    data.removeValue(forKey: "post_processor")
    data.removeValue(forKey: "decoder")
    let caption = try AutoTokenizer.from(tokenizerConfig: Config(options), tokenizerData: Config(data))
    // The threshold is calibrated for this vocabulary only. Caption scores stay intact.
    guard config.family == .v4, config.dit.textTokenizerRepo == "sbintuitions/modernbert-ja-310m" else {
        return LocalTokenizers(text: caption, caption: caption, forcedIDs: [:])
    }
    guard var model = data["model"]?.dictionary(), var vocab = model["vocab"]?.array() else {
        throw IrodoriTTSError.tokenizer("Missing v4 Unigram vocabulary")
    }
    for i in vocab.indices {
        guard let pair = vocab[i].array(), pair.count == 2, let piece = pair[0].string(),
              let score = pair[1].floating(), V4TokenSplit.disabled(piece, score: score) else { continue }
        vocab[i] = Config([pair[0], Config(Float(-1e9))])
    }
    model["vocab"] = Config(vocab)
    data["model"] = Config(model)
    let text = try AutoTokenizer.from(tokenizerConfig: Config(options), tokenizerData: Config(data))
    // Forced pieces contain no whitespace. A standalone metaspace has zero
    // source width. Keep the original token if a split loses any characters.
    // Swift Unigram can return the unknown ID for a missing vocabulary entry.
    func knownID(_ token: String) -> Int? {
        guard let id = text.convertTokenToId(token), id != text.unknownTokenId else { return nil }
        return id
    }
    var forcedIDs = [String: [Int32]]()
    for (word, parts) in V4TokenSplit.forced where knownID(word) != nil {
        let pieces = parts.flatMap { part in
            knownID(part) != nil ? [part] : text.tokenize(text: part).filter { $0 != "▁" }
        }
        let ids = pieces.compactMap(knownID)
        if ids.count == pieces.count && pieces.joined().replacingOccurrences(of: "▁", with: "") == word {
            forcedIDs[word] = ids.map(Int32.init)
        }
    }
    return LocalTokenizers(text: text, caption: caption, forcedIDs: forcedIDs)
}
