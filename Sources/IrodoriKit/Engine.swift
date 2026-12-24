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
        try Task.checkCancellation()
        let request = input.request
        let start = ProcessInfo.processInfo.systemUptime
        try network.select(request.adapter.flatMap { options.adapters[$0] })
        let adapter = StageInterval(from: start)
        let c = network.v5Conditions(input)
        eval([c.text, c.speaker, c.voice, c.style, c.plain].compactMap { $0 })
        let encode = StageInterval(from: adapter.end)
        let length = try network.v5TargetLength(c, seconds: request.seconds, continuing: false)
        let duration = StageInterval(from: encode.end)
        let latent = try network.sampleV5(c, frames: length.frames, seed: request.seed ?? 0)
        var samples = length.samples
        let s = config.sampler
        if s.trimTail, request.seconds == nil {
            let end = irodoriFindSilencePoint(latent[0], windowSize: s.tailWindowSize,
                                             stdThreshold: s.tailStdThreshold, meanThreshold: s.tailMeanThreshold)
            if end > 0 { samples = min(samples, end * config.audioDownsampleFactor) }
        }
        let values = latent.asArray(Float.self)
        guard values.count == length.frames * 32, values.allSatisfy(\.isFinite) else {
            throw IrodoriTTSError.generation("Invalid sampled latent")
        }
        return Latent(id: request.id, normalizedText: input.normalizedText, values: values, samples48k: samples,
                      prepare: input.interval, adapter: adapter, encode: encode, duration: duration,
                      sample: StageInterval(from: duration.end), precision: precision)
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
    public let generator: GeneratorKind
    public let samplingSteps: Int
    private let frontend: Frontend
    private let sampler: Sampler
    private let decoder: Decoder

    public init(_ options: EngineOptions) async throws {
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
    /// Completed outputs are retained by the caller. No unbounded queue or implicit tensor padding.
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
        guard let first = requests.first else { return }
        var input = try await capture { try await self.frontend.prepare(first) }
        var pending: Result<Latent, Error>?
        for i in requests.indices {
            // At most one next input and one previous latent are outstanding.
            // Keep failed stages in their own slot so the neighbours still finish.
            let prior = pending
            async let delivered: Void = deliver(prior, at: i - 1, emit: emit)
            async let ahead = prepareNext(requests, at: i + 1)
            pending = try await capture { try await self.sampler.generate(input.get()) }
            try await delivered
            if let next = try await ahead { input = next }
        }
        try await deliver(pending, at: requests.count - 1, emit: emit)
    }

    private func prepareNext(_ requests: [SpeechRequest], at index: Int) async throws -> Result<Prepared, Error>? {
        guard index < requests.count else { return nil }
        return try await capture { try await self.frontend.prepare(requests[index]) }
    }

    private func deliver(_ latent: Result<Latent, Error>?, at index: Int,
                         emit: @Sendable (Int, Result<Speech, Error>) async throws -> Void) async throws {
        guard let latent else { return }
        let result = try await capture { try await self.decoder.render(latent.get()) }
        try Task.checkCancellation()
        try await emit(index, result)
    }

    package static func releaseCachedMemory() {
        MLX.Memory.clearCache()
    }
}
