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
private struct LoudnessMeter {
    var shelf = IrodoriBiquad(
        b0: 1.53518288636375, b1: -2.691804030199196, b2: 1.198426263333146,
        a1: -1.69069958659869, a2: 0.73250470609639)
    var highPass = IrodoriBiquad(
        b0: 0.995044297017892, b1: -1.990088594035783, b2: 0.995044297017892,
        a1: -1.990076284018423, a2: 0.990100904053144)
    let hop = 4_800
    var hops = [Double]()
    var count = 0
    var peak = 0.0

    mutating func append(_ sample: Float) {
        if count.isMultiple(of: hop) { hops.append(0) }
        peak = max(peak, abs(Double(sample)))
        let y = highPass.filter(shelf.filter(Double(sample)))
        hops[count / hop] += y * y
        count += 1
    }

    mutating func finish() -> Double {
        while count < 5 * hop { append(0) }
        let energies = (0...(hops.count - 4)).map { i in
            hops[i..<(i + 4)].reduce(0, +) / Double(4 * hop)
        }
        let absolute = energies.filter { -0.691 + 10 * log10($0) > -70 }
        guard !absolute.isEmpty else { return -70 }
        let threshold = absolute.reduce(0, +) / Double(absolute.count) * 0.1
        let gated = absolute.filter { $0 > threshold }
        return -0.691 + 10 * log10(gated.reduce(0, +) / Double(gated.count))
    }
}

/// Reflect the partial hop at the right edge after applying the full recording gain.
private func irodoriV5CodecInput(_ samples: [Float], hop: Int, gain: Float) throws -> [Float] {
    guard samples.count >= hop else { throw IrodoriTTSError.generation("Expected at least one frame") }
    var input = samples.map { $0 * gain }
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

    static func prepare(_ url: URL, config: IrodoriTTSConfig, history: Bool = false, grouped: Bool = false) throws -> [Float] {
        let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
        let format = file.processingFormat
        let spec = config.codec
        let hop = spec.hopLength
        guard format.sampleRate == Double(spec.sampleRate), (1...2).contains(format.channelCount),
              file.length >= hop else {
            throw IrodoriTTSError.generation("Use a 48 kHz mono or stereo recording of at least 40 ms")
        }
        // Upstream clips one reference before normalization. Lists and history use
        // the entire file's gain. Retain only the needed windows and their context.
        let full = grouped || history
        let length = full ? Int(file.length) : min(Int(file.length), Int(config.maxReferenceSeconds * Double(spec.sampleRate)))
        let total = spec.frames(samples: length)
        let keep = history ? min(config.maxPrefixFrames, config.maxClipFrames) : config.referenceFrames
        let first = history ? max(0, (total - keep - 96) / 80 * 80) : 0
        let last = history ? length : min(length, (keep + 96) * hop)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 65536) else {
            throw IrodoriTTSError.generation("Invalid reference")
        }
        var meter = LoudnessMeter()
        var mono = [Float]()
        mono.reserveCapacity(last - first * hop)
        var offset = 0
        while offset < length {
            try Task.checkCancellation()
            try file.read(into: buffer, frameCount: AVAudioFrameCount(min(Int(buffer.frameCapacity), length - offset)))
            guard let channels = buffer.floatChannelData, buffer.frameLength > 0 else {
                throw IrodoriTTSError.generation("Incomplete reference")
            }
            for i in 0..<Int(buffer.frameLength) {
                let x = format.channelCount == 1 ? channels[0][i] : (channels[0][i] + channels[1][i]) * 0.5
                guard x.isFinite else { throw IrodoriTTSError.generation("Invalid reference sample") }
                meter.append(x)
                if offset >= first * hop && offset < last { mono.append(x) }
                offset += 1
            }
        }
        guard meter.peak > 1e-6 else { throw IrodoriTTSError.generation("Silent reference") }
        let target = history ? -16 : config.sampler.refNormalizeDB
        var gain = target.map { pow(10, (Double($0) - meter.finish()) / 20) } ?? 1
        if target != nil || config.sampler.refEnsureMax { gain = min(gain, 1 / meter.peak) }
        return try irodoriV5CodecInput(mono, hop: hop, gain: Float(gain))
    }

    func encode(_ url: URL, config: IrodoriTTSConfig, history: Bool = false, grouped: Bool = false) throws -> [Float] {
        let input = try Self.prepare(url, config: config, history: history, grouped: grouped)
        let hop = config.codec.hopLength, width = config.codec.latentDimension
        let keep = history ? min(config.maxPrefixFrames, config.maxClipFrames) : config.referenceFrames
        let frames = input.count / hop
        var latent = [Float](repeating: 0, count: frames * width)
        for cursor in stride(from: 0, to: frames, by: 80) {
            try Task.checkCancellation()
            let left = max(0, min(cursor - 8, frames - 96))
            let right = min(frames, left + 96)
            try autoreleasepool {
                let samples = Array(input[(left * hop)..<(right * hop)])
                let audio = try floatArray([1, 1, samples.count], values: samples)
                let stats = try tensor(model.prediction(from: features(["waveform": audio])), "out_0")
                guard stats.dataType == .float32, stats.shape.map(\.intValue) == [1, width, right - left] else {
                    throw IrodoriTTSError.generation("Incompatible DACVAE encoder")
                }
                let source = stats.dataPointer.assumingMemoryBound(to: Float.self)
                let strides = stats.strides.map(\.intValue)
                for i in cursor..<min(cursor + 80, frames) {
                    for j in 0..<width { latent[i * width + j] = source[j * strides[1] + (i - left) * strides[2]] }
                }
            }
        }
        return history ? Array(latent.suffix(keep * width)) : Array(latent.prefix(keep * width))
    }
}
