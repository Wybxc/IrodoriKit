import Foundation
import MLX

/// K-weighting at the 48 kHz DACVAE sample rate. These are the two biquads
/// used by audiotools' default pyloudnorm meter (high shelf, then high pass).
private struct IrodoriBiquad {
    let b0, b1, b2, a1, a2: Double
    var s1 = 0.0, s2 = 0.0

    mutating func filter(_ x: Double) -> Double {
        let y = b0 * x + s1
        s1 = b1 * x - a1 * y + s2
        s2 = b2 * x - a2 * y
        return y
    }
}

/// Integrated loudness with 400 ms windows, a 100 ms hop and two-stage gating.
/// Keep just the energies of the hops, even for a two-minute reference.
func irodoriV5Loudness(_ samples: [Float]) -> Double {
    var shelf = IrodoriBiquad(
        b0: 1.53518288636375, b1: -2.691804030199196, b2: 1.198426263333146,
        a1: -1.69069958659869, a2: 0.73250470609639)
    var highPass = IrodoriBiquad(
        b0: 0.995044297017892, b1: -1.990088594035783, b2: 0.995044297017892,
        a1: -1.990076284018423, a2: 0.990100904053144)
    let hop = 4_800
    // AudioSignal pads short inputs to 500 ms before filtering. The final
    // window is then zero-padded after filtering to include any partial hop.
    let length = max(5 * hop, samples.count)
    var hops = [Double](repeating: 0, count: (length + hop - 1) / hop)
    for i in 0..<length {
        let x = i < samples.count ? Double(samples[i]) : 0
        let y = highPass.filter(shelf.filter(x))
        hops[i / hop] += y * y
    }
    let energies = (0...(hops.count - 4)).map { i in
        hops[i..<(i + 4)].reduce(0, +) / Double(4 * hop)
    }
    let absolute = energies.filter { -0.691 + 10 * log10($0) > -70 }
    guard !absolute.isEmpty else { return -70 }
    let threshold = absolute.reduce(0, +) / Double(absolute.count) * 0.1
    let gated = absolute.filter { $0 > threshold }
    return -0.691 + 10 * log10(gated.reduce(0, +) / Double(gated.count))
}

/// Normalize mono reference audio, then reflect at the right edge before
/// encoding. DACVAE's default zero padding changes the last speaker patch.
func irodoriV5CodecInput(_ audio: MLXArray, hop: Int, targetDB: Float?, ensureMax: Bool) throws -> MLXArray {
    guard hop > 0, audio.ndim == 1, audio.size >= hop else {
        throw IrodoriTTSError.generation("Expected at least one frame of mono audio")
    }
    let samples = audio.asType(.float32).asArray(Float.self)
    guard samples.allSatisfy(\.isFinite) else {
        throw IrodoriTTSError.generation("Non-finite Irodori audio")
    }
    var gain = targetDB.map { pow(10, (Double($0) - irodoriV5Loudness(samples)) / 20) } ?? 1
    if targetDB != nil || ensureMax {
        let peak = samples.reduce(0.0) { max($0, abs(Double($1))) }
        if peak > 0 { gain = min(gain, 1 / peak) }
    }
    var input = audio.asType(.float32) * Float(gain)
    let pad = (hop - audio.size % hop) % hop
    if pad > 0 {
        let indices = MLX.arange(audio.size - 2, audio.size - 2 - pad, step: -1, dtype: .int32)
        input = concatenated([input, input[indices]], axis: 0)
    }
    return input.reshaped(1, -1, 1)
}
