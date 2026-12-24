import Foundation
import MLX
import Tokenizers

/// Contiguous [frame,32] is the only large tensor crossing the GPU/codec boundary.
private struct Latent: Sendable {
    let id: String?
    let normalizedText: String
    let values: [Float]
    let samples48k: Int
    let prepare, adapter, encode, duration, sample: StageInterval
    let precision: String
}

private actor Sampler {
    let network: IrodoriTTSModel
    let options: EngineOptions
    nonisolated let config: IrodoriTTSConfig
    nonisolated let precision: String

    init(_ options: EngineOptions) throws {
        self.options = options
        let loaded = try IrodoriTTSModel.load(options)
        config = loaded.config
        precision = loaded.precision
        network = loaded
    }

    func generate(_ input: Prepared) throws -> Latent {
        try generateGroup([input])[0]
    }

    func generateGroup(_ inputs: [Prepared]) throws -> [Latent] {
        try Task.checkCancellation()
        let start = ProcessInfo.processInfo.systemUptime
        try network.select(inputs[0].request.adapter.flatMap { options.adapters[$0] })
        let adapter = StageInterval(from: start)
        let conditions = inputs.map(network.v5Conditions)
        eval(conditions.flatMap { c in [c.text, c.speaker, c.voice, c.style, c.plain].compactMap { $0 } })
        let encode = StageInterval(from: adapter.end)
        let lengths = try zip(conditions, inputs).map { c, input in
            try network.v5TargetLength(c, seconds: input.request.seconds, continuing: false)
        }
        let duration = StageInterval(from: encode.end)
        let frames = lengths.map(\.frames)
        let seeds = inputs.map { $0.request.seed ?? 0 }
        let latents: [MLXArray]
        if canPack(frames, request: inputs[0].request) {
            let group = SamplingBatch(conditions, lengths: frames)
            let batch = try network.sampleV5(group, seeds: seeds)
            latents = frames.indices.map { batch[$0, 0..<frames[$0]] }
        } else {
            // A predicted duration may be much longer than its neighbours.
            // Reuse the conditions, but never pad a small row to an unbounded size.
            latents = try inputs.indices.map { i in
                try network.sampleV5(SamplingBatch([conditions[i]], lengths: [frames[i]]), seeds: [seeds[i]])[0]
            }
        }
        let sample = StageInterval(from: duration.end)
        let s = config.sampler
        return try inputs.indices.map { i in
            let input = inputs[i], length = lengths[i]
            let latent = latents[i]
            var samples = length.samples
            if s.trimTail, input.request.seconds == nil {
                let end = irodoriFindSilencePoint(latent, windowSize: s.tailWindowSize,
                    stdThreshold: s.tailStdThreshold, meanThreshold: s.tailMeanThreshold)
                if end > 0 { samples = min(samples, end * config.audioDownsampleFactor) }
            }
            let values = latent.asArray(Float.self)
            guard values.count == length.frames * 32, values.allSatisfy(\.isFinite) else {
                throw IrodoriTTSError.generation("Invalid sampled latent")
            }
            return Latent(id: input.request.id, normalizedText: input.normalizedText, values: values,
                          samples48k: samples, prepare: input.interval, adapter: adapter, encode: encode,
                          duration: duration, sample: sample, precision: precision)
        }
    }
}

private actor Decoder {
    private enum Graph {
        case standard(StandardDecoder)
        case fast(FastDecoder)
    }
    private let graph: Graph
    let sampleRate: Int

    init(_ options: EngineOptions) throws {
        sampleRate = options.decoder.sampleRate
        let folder = CodecAssets(options.decoder).folder(in: options.codec)
        switch options.decoder {
        case .standard: graph = .standard(try StandardDecoder(folder: folder))
        case .fast: graph = .fast(try FastDecoder(url: folder.appending(path: "ANE128.mlmodelc")))
        }
    }

    func render(_ latent: Latent) throws -> Speech {
        try Task.checkCancellation()
        let start = ProcessInfo.processInfo.systemUptime
        var pcm: [Float]
        switch graph {
        case .standard(let decoder): pcm = try decoder.render(latent.values)
        case .fast(let decoder): pcm = try decoder.render(latent.values)
        }
        let count = (latent.samples48k * sampleRate + 24000) / 48000
        guard count > 0, count <= pcm.count, pcm.allSatisfy(\.isFinite) else {
            throw IrodoriTTSError.generation("Invalid waveform from Core ML")
        }
        pcm.removeLast(pcm.count - count)
        let metrics = InferenceMetrics(prepare: latent.prepare, adapter: latent.adapter, encode: latent.encode,
                                       duration: latent.duration, sample: latent.sample, decode: StageInterval(from: start),
                                       frames: latent.values.count / 32, precision: latent.precision)
        return Speech(id: latent.id, normalizedText: latent.normalizedText, samples: pcm,
                      sampleRate: sampleRate, metrics: metrics)
    }

}

/// A long-lived local engine. Concurrent calls may interleave at stage boundaries.
/// Each stage owns its device state. Ordering and lookahead limits apply per batch.
/// Cancellation and sink errors stop that call. The engine remains usable.
public final class IrodoriEngine: Sendable {
    public let options: EngineOptions
    public let precision: String
    public let capabilities: ModelCapabilities
    public let generator: GeneratorKind
    public let samplingSteps: Int
    private let frontend: Frontend
    private let sampler: Sampler
    private let decoder: Decoder

    public init(_ options: EngineOptions) async throws {
        if let width = options.microBatchSize, !(1...8).contains(width) {
            throw IrodoriTTSError.generation("Use a micro-batch size from 1 through 8")
        }
        self.options = options
        guard FileManager.default.isReadableFile(atPath: options.checkpointFile.path) else {
            throw IrodoriTTSError.weights("Missing or unreadable checkpoint at \(options.checkpointFile.path)")
        }
        let directory = options.tokenizerDirectory
        let tokenizer: any Tokenizers.Tokenizer
        do { tokenizer = try loadTokenizer(directory) }
        catch { throw IrodoriTTSError.tokenizer("Cannot load \(directory.path). \(error.localizedDescription)") }
        let worker = try Sampler(options)
        precision = worker.precision
        capabilities = worker.config.capabilities
        generator = worker.config.generator
        samplingSteps = worker.config.sampler.numSteps
        sampler = worker
        frontend = Frontend(tokenizer: tokenizer, config: worker.config, options: options)
        decoder = try Decoder(options)
    }

    public func synthesize(_ request: SpeechRequest) async throws -> Speech {
        try request.validate(options)
        let input = try await frontend.prepare(request)
        let latent = try await sampler.generate(input)
        return try await decoder.render(latent)
    }

    /// Ordered, bounded batch. The sink applies backpressure and may throw to stop production.
    /// Completed outputs are retained by the caller. The pipeline pads only compatible, bounded groups.
    /// Returns the schedule used for this batch. Explicit modes override automatic selection.
    @discardableResult
    public func batch(_ requests: [SpeechRequest], mode: BatchMode = .auto,
                      emit: @Sendable (Int, Speech) async throws -> Void) async throws -> BatchMode {
        let schedule = mode.resolved(for: options.decoder, count: requests.count)
        if schedule == .serial {
            for (i, request) in requests.enumerated() {
                try await emit(i, synthesize(request))
            }
        } else {
            for request in requests { try request.validate(options) }
            try await pipeline(requests) { index, result in try await emit(index, result.get()) }
        }
        return schedule
    }

    /// Callers have already validated the inputs. Report device errors per
    /// utterance. Cancellation and sink errors terminate the current batch.
    package func renderValidated(_ requests: [SpeechRequest], mode: BatchMode,
                                 emit: @Sendable (Int, Result<Speech, Error>) async throws -> Void) async throws {
        if mode.resolved(for: options.decoder, count: requests.count) == .pipeline {
            try await pipeline(requests, emit: emit)
        } else {
            for (index, request) in requests.enumerated() {
                let result = try await capture {
                    let input = try await self.frontend.prepare(request)
                    let latent = try await self.sampler.generate(input)
                    return try await self.decoder.render(latent)
                }
                try Task.checkCancellation()
                try await emit(index, result)
            }
        }
    }

    private func capture<T: Sendable>(_ body: () async throws -> T) async throws -> Result<T, Error> {
        try Task.checkCancellation()
        do { return .success(try await body()) }
        catch is CancellationError { throw CancellationError() }
        catch {
            try Task.checkCancellation()
            return .failure(error)
        }
    }

    private func pipeline(_ requests: [SpeechRequest],
                          emit: @Sendable (Int, Result<Speech, Error>) async throws -> Void) async throws {
        let width = options.microBatchSize ?? (generator == .rf && options.decoder == .standard ? 2 : 1)
        let groups = microBatchRanges(requests, limit: width)
        guard let first = groups.first else { return }
        var inputs = try await prepare(requests[first])
        var pending: [Slot] = []
        for (index, range) in groups.enumerated() {
            try Task.checkCancellation()
            let previous = pending
            let next = index + 1 < groups.count ? requests[groups[index + 1]] : requests[0..<0]
            async let delivered: Void = deliver(previous, at: range.lowerBound - previous.count, emit: emit)
            async let ahead = prepare(next)
            pending = try await sampleGroup(inputs)
            try await delivered
            inputs = try await ahead
        }
        try await deliver(pending, at: requests.count - pending.count, emit: emit)
    }

    private typealias Slot = Result<Latent, Error>

    private func prepare(_ requests: ArraySlice<SpeechRequest>) async throws -> [Result<Prepared, Error>] {
        var prepared: [Result<Prepared, Error>] = []
        for request in requests {
            prepared.append(try await capture { try await self.frontend.prepare(request) })
        }
        return prepared
    }

    private func sampleGroup(_ prepared: [Result<Prepared, Error>]) async throws -> [Slot] {
        let inputs = prepared.compactMap { try? $0.get() }
        if inputs.count == prepared.count && inputs.count > 1,
           inputs.dropFirst().allSatisfy({ $0.compatible(with: inputs[0]) }) {
            do {
                return try await sampler.generateGroup(inputs).map(Slot.success)
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                // Retry independently to attribute failures to the right line.
            }
        }
        var slots: [Slot] = []
        for input in prepared {
            slots.append(try await capture { try await self.sampler.generate(input.get()) })
        }
        return slots
    }

    private func deliver(_ slots: [Slot], at start: Int,
                         emit: @Sendable (Int, Result<Speech, Error>) async throws -> Void) async throws {
        for (i, slot) in slots.enumerated() {
            let result = try await capture { try await self.decoder.render(slot.get()) }
            try Task.checkCancellation()
            try await emit(start + i, result)
        }
    }

    package static func releaseCachedMemory() {
        MLX.Memory.clearCache()
    }
}

/// Bound padded work and memory including text, speaker, style and tag CFG replicas.
private func canPack(_ frames: [Int], request: SpeechRequest) -> Bool {
    guard frames.count > 1 else { return true }
    let branches = 3 + (request.reference == nil && request.voice == nil ? 0 : 1) + (request.style == nil ? 0 : 1)
    let longest = frames.max()!
    return longest * 4 <= frames.min()! * 5 && longest * frames.count * branches <= 3200
}

/// Group adjacent lines only. Predicted durations are checked again inside the sampler.
func microBatchRanges(_ requests: [SpeechRequest], limit: Int) -> [Range<Int>] {
    var groups: [Range<Int>] = []
    var start = 0
    while start < requests.count {
        let first = requests[start]
        var end = start + 1
        while end < min(start + limit, requests.count) {
            let next = requests[end]
            guard next.adapter == first.adapter, (first.seconds == nil) == (next.seconds == nil) else { break }
            if first.seconds != nil {
                let frames = requests[start...end].compactMap { $0.seconds.map { Int(ceil($0 * 25)) } }
                if !canPack(frames, request: first) { break }
            }
            end += 1
        }
        groups.append(start..<end)
        start = end
    }
    return groups
}
