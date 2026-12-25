import Foundation
import AVFoundation
import CoreML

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
func irodoriV5CodecInput(_ samples: [Float], hop: Int, targetDB: Float?, ensureMax: Bool) throws -> [Float] {
    guard hop > 0, samples.count >= hop else {
        throw IrodoriTTSError.generation("Expected at least one frame of mono audio")
    }
    guard samples.allSatisfy(\.isFinite) else {
        throw IrodoriTTSError.generation("Non-finite Irodori audio")
    }
    var gain = targetDB.map { pow(10, (Double($0) - irodoriV5Loudness(samples)) / 20) } ?? 1
    if targetDB != nil || ensureMax {
        let peak = samples.reduce(0.0) { max($0, abs(Double($1))) }
        if peak > 0 { gain = min(gain, 1 / peak) }
    }
    var input = samples.map { $0 * Float(gain) }
    let pad = (hop - samples.count % hop) % hop
    for i in 0..<pad { input.append(input[samples.count - 2 - i]) }
    return input
}

/// Local, startup-registered recordings only. Cached values are codec latents,
/// so the speaker network is re-evaluated after an adapter change.
final class ReferenceEncoder {
    let model: MLModel

    init(folder: URL) throws {
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        let root = CodecAssets.reference.folder(in: folder)
        model = try MLModel(contentsOf: root.appending(path: "dacvae_encode_stats.mlmodelc"), configuration: config)
    }

    func encode(_ url: URL, config: IrodoriTTSConfig, history: Bool = false) throws -> [Float] {
        let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
        let format = file.processingFormat
        // History needs the end, keeping the original frame grid and final partial hop.
        // Bound normalization to the last two minutes even for a very long recording.
        if history { file.framePosition = max(0, (file.length / 1920 - 3000) * 1920) }
        let count = history ? file.length - file.framePosition : min(file.length, Int64(config.referenceFrames * 1920))
        guard format.sampleRate == 48000, (1...2).contains(format.channelCount),
              count >= 1920,
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count)) else {
            throw IrodoriTTSError.generation("Use a 48 kHz mono or stereo reference of at least 40 ms")
        }
        try file.read(into: buffer)
        guard let channels = buffer.floatChannelData else { throw IrodoriTTSError.generation("Invalid reference") }
        let mono = (0..<Int(buffer.frameLength)).map { i in
            format.channelCount == 1 ? channels[0][i] : (channels[0][i] + channels[1][i]) * 0.5
        }
        guard mono.contains(where: { abs($0) > 1e-6 }) else {
            throw IrodoriTTSError.generation("Silent reference")
        }
        let input = try irodoriV5CodecInput(mono, hop: 1920, targetDB: history ? -16 : config.sampler.refNormalizeDB,
                                            ensureMax: history || config.sampler.refEnsureMax)
        let frames = input.count / 1920
        var latent = [Float](repeating: 0, count: frames * 32)
        for cursor in stride(from: 0, to: frames, by: 80) {
            try Task.checkCancellation()
            let left = max(0, min(cursor - 8, frames - 96))
            let right = min(frames, left + 96)
            try autoreleasepool {
                let samples = Array(input[(left * 1920)..<(right * 1920)])
                let audio = try floatArray([1, 1, samples.count], values: samples)
                let stats = try tensor(model.prediction(from: features(["waveform": audio])), "out_0")
                guard stats.dataType == .float32, stats.shape.map(\.intValue) == [1, 32, right - left] else {
                    throw IrodoriTTSError.generation("Incompatible DACVAE encoder")
                }
                let source = stats.dataPointer.assumingMemoryBound(to: Float.self)
                let strides = stats.strides.map(\.intValue)
                for i in cursor..<min(cursor + 80, frames) {
                    for j in 0..<32 { latent[i * 32 + j] = source[j * strides[1] + (i - left) * strides[2]] }
                }
            }
        }
        return latent
    }
}
