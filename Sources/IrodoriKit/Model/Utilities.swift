import CryptoKit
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

private func irodoriSanitizedTokenizerData(_ data: Data, name: String) throws -> Data {
    guard var json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
        throw IrodoriTTSError.tokenizer("Expected a JSON object in \(name)")
    }
    if name == "tokenizer.json" {
        json["post_processor"] = NSNull()
        json["decoder"] = NSNull()
    } else {
        // Force swift-transformers to instantiate UnigramTokenizer (not BPE).
        json["tokenizer_class"] = "XLMRobertaTokenizer"
        if let mml = json["model_max_length"] as? NSNumber, mml.doubleValue > 1_000_000 {
            json["model_max_length"] = 4096
        }
    }
    return try JSONSerialization.data(withJSONObject: json)
}

/// Write sanitized copies of a bundled tokenizer's JSON files into the user
/// cache, leaving the downloaded files (often symlinks into a shared HF blob
/// store) untouched.
/// Each content version is immutable and published only after both files are
/// sanitized, so concurrent callers (including other processes) cannot see a
/// partially prepared tokenizer or modify one another's copy.
func irodoriSanitizedTokenizerCopy(of source: URL, cacheDirectory: URL? = nil) throws -> URL {
    let fm = FileManager.default
    let names = ["tokenizer.json", "tokenizer_config.json"]
    let files = try names.map { name in
        (name: name, data: try Data(contentsOf: source.appendingPathComponent(name)))
    }
    var hash = SHA256()
    for file in files {
        hash.update(data: Data(SHA256.hash(data: file.data)))
    }
    let key = hash.finalize().map { String(format: "%02x", $0) }.joined()
    let caches = try cacheDirectory ?? fm.url(
        for: .cachesDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
    let root = caches.appendingPathComponent("IrodoriKit/tokenizer", isDirectory: true)
    // Version the sanitization scheme as well as the source contents.
    let dest = root.appendingPathComponent("v2-\(key)", isDirectory: true)
    if fm.fileExists(atPath: dest.path) { return dest }

    try fm.createDirectory(at: root, withIntermediateDirectories: true)
    let staging = root.appendingPathComponent(".\(UUID().uuidString)", isDirectory: true)
    try fm.createDirectory(at: staging, withIntermediateDirectories: false)
    defer { try? fm.removeItem(at: staging) }
    for file in files {
        let data = try irodoriSanitizedTokenizerData(file.data, name: file.name)
        try data.write(to: staging.appendingPathComponent(file.name), options: .atomic)
    }
    do {
        // A rename within the same directory publishes both files atomically.
        try fm.moveItem(at: staging, to: dest)
    } catch {
        // Another caller may have published this exact content while we prepared it.
        guard fm.fileExists(atPath: dest.path) else { throw error }
    }
    return dest
}

/// Wall-clock phase timings of one Irodori-TTS generation, in seconds.
struct IrodoriTTSTimings: Sendable {
    /// Text, caption and speaker conditioning, including any raw reference audio encoding.
    var encode: Double = 0
    /// DACVAE reference encoding included in `encode`. Zero when using prepared conditioning or no reference.
    var referenceEncode: Double = 0
    var duration: Double = 0
    var sampler: Double = 0
    /// DACVAE decode plus silence trimming.
    var decode: Double = 0
    /// Latent frames requested from the sampler (predicted or manual duration).
    var latentFrames: Int = 0
}
