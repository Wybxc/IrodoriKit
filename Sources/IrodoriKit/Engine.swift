import Foundation
import MLX
import Tokenizers

/// Contiguous codec data is the only large tensor crossing the GPU/codec boundary.
private struct Latent: Sendable {
    let id: String?
    let normalizedText: String
    let frames: CodecFrames
    let referenceFrames: Int?
    let prefixFrames: Int?
    let nativeSamples: Int
    let history: CodecFrames
    var audible: CodecFrames { frames.prefix(frames.spec.frames(samples: nativeSamples)) }
    let prepare, adapter, encode, duration, sample: StageInterval
    let precision: String
    let sampling: SamplingExecution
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

    // The actor fixes the checkpoint and precision. Only keep a few recent voices.
    private struct CachedSpeaker {
        let adapter: String?
        let audio: CodecFrames?
        let digest: String?
        let state: MLXArray
    }
    private var speakers = [CachedSpeaker]()

    private func speaker(_ input: Prepared) throws -> MLXArray? {
        let file = input.request.embedding.flatMap { options.embeddings[$0] }
        guard file != nil || input.reference != nil else { return nil }
        let digest = file.flatMap { options.fileDigests.digest(of: $0) }
        if file != nil && digest == nil { throw CocoaError(.fileReadNoSuchFile) }
        if let index = speakers.firstIndex(where: {
            $0.adapter == input.request.adapter && $0.digest == digest && $0.audio == input.reference
        }) {
            let cached = speakers.remove(at: index)
            speakers.append(cached)
            return cached.state
        }
        let model = network.model
        let state: MLXArray
        if let file {
            state = try speakerEmbedding(file, width: config.dit.speakerDim, dtype: model.inProj.weight.dtype)
        } else if let audio = input.reference {
            let latent = MLXArray(audio.values).reshaped(1, -1, config.dit.latentDim)
            let patches = irodoriV5Patch(latent, size: config.dit.speakerPatchSize)
            let x = model.speakerNorm(model.speakerEncoder(patches, mask: nil))
            state = concatenated([x.mean(axis: 1, keepDims: true), x], axis: 1)
        } else { return nil }
        eval(state)
        if speakers.count == 4 { speakers.removeFirst() }
        speakers.append(CachedSpeaker(adapter: input.request.adapter, audio: input.reference, digest: digest, state: state))
        return state
    }

    func generate(_ input: Prepared, requestedRows: Int = 1) throws -> Latent {
        try generateGroup([input], requestedRows: requestedRows)[0]
    }

    func generateGroup(_ inputs: [Prepared], requestedRows: Int) throws -> [Latent] {
        try Task.checkCancellation()
        let start = ProcessInfo.processInfo.systemUptime
        try network.select(inputs[0].request.adapter.flatMap { options.adapters[$0] })
        let adapter = StageInterval(from: start)
        var conditions = try inputs.map { network.conditionsFor($0, speaker: try speaker($0)) }
        eval(conditions.flatMap { c in [c.text, c.speaker, c.voice, c.style, c.plain].compactMap { $0 } })
        let encode = StageInterval(from: adapter.end)
        let lengths = try zip(conditions, inputs).map { c, input in
            try network.targetLength(c, input: input)
        }
        for i in inputs.indices where !inputs[i].history.isEmpty {
            let capacity = config.maxClipFrames - lengths[i].frames
            let tail = inputs[i].history.suffix(capacity)
            let latent = MLXArray(tail.values).reshaped(1, -1, config.dit.latentDim)
            try conditions[i].addPrefix(latent, model: network.model)
        }
        let duration = StageInterval(from: encode.end)
        let frames = lengths.map(\.frames)
        let seeds = inputs.map { $0.request.seed ?? 0 }
        let latents: [(MLXArray, SamplingExecution)]
        let group = SamplingBatch(conditions, lengths: frames)
        func sample(_ batch: SamplingBatch, seeds: [Int]) throws -> (MLXArray, SamplingExecution) {
            var execution = SamplingExecution(requestedRows: requestedRows, actualRows: batch.rows.count)
            let result = try network.sampleLatents(batch, seeds: seeds, execution: &execution)
            return (result, execution)
        }
        if canPack(frames, request: inputs[0].request, context: group.contextWidth) {
            let (batch, execution) = try sample(group, seeds: seeds)
            latents = frames.indices.map { (batch[$0, 0..<frames[$0]], execution) }
        } else {
            // A predicted duration may be much longer than its neighbours.
            // Reuse the conditions, but never pad a small row to an unbounded size.
            latents = try inputs.indices.map { i in
                let (batch, execution) = try sample(SamplingBatch([conditions[i]], lengths: [frames[i]]), seeds: [seeds[i]])
                return (batch[0], execution)
            }
        }
        let sample = StageInterval(from: duration.end)
        let s = config.sampler
        return try inputs.indices.map { i in
            let input = inputs[i], length = lengths[i]
            let (latent, execution) = latents[i]
            var samples = length.samples
            if s.trimTail, input.request.seconds == nil {
                let end = irodoriFindSilencePoint(latent, windowSize: s.tailWindowSize,
                    stdThreshold: s.tailStdThreshold, meanThreshold: s.tailMeanThreshold)
                if end > 0 { samples = min(samples, end * config.audioDownsampleFactor) }
            }
            let values = latent.asArray(Float.self)
            let generated = try CodecFrames(values, spec: config.codec)
            guard generated.count == length.frames, values.allSatisfy(\.isFinite) else {
                throw IrodoriTTSError.generation("Invalid sampled latent")
            }
            return Latent(id: input.request.id, normalizedText: input.normalizedText, frames: generated,
                          referenceFrames: input.reference?.count,
                          prefixFrames: input.history.isEmpty ? nil : conditions[i].start,
                          nativeSamples: samples, history: input.history.suffix(config.codec.frameRate), prepare: input.interval, adapter: adapter, encode: encode,
                          duration: duration, sample: sample, precision: precision,
                          sampling: execution)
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
        let folder = try options.decoderAssets().directory
        switch options.decoder {
        case .standard: graph = .standard(try StandardDecoder(folder: folder, gpuFraction: options.gpuDecodeFraction))
        case .fast: graph = .fast(try FastDecoder(url: folder.appending(path: "ANE128.mlmodelc")))
        }
    }

    func render(_ latent: Latent) async throws -> Speech {
        let cancellation = DecoderCancellation()
        return try await withTaskCancellationHandler {
            try renderSynchronously(latent, cancellation: cancellation)
        } onCancel: {
            cancellation.cancel()
        }
    }

    private func renderSynchronously(_ latent: Latent, cancellation: DecoderCancellation) throws -> Speech {
        try Task.checkCancellation()
        let start = ProcessInfo.processInfo.systemUptime
        var pcm: [Float]
        var stage3: DecoderExecution?
        let spec = latent.frames.spec
        let values = latent.history.isEmpty ? latent.frames.values : latent.history.values + latent.frames.values
        switch graph {
        case .standard(let decoder):
            let result = try decoder.render(values, cancellation: cancellation)
            pcm = result.samples
            stage3 = result.execution
        case .fast(let decoder): pcm = try decoder.render(values)
        }
        try Task.checkCancellation()
        let discard = spec.outputSamples(latent.history.count * spec.hopLength, at: sampleRate)
        guard discard <= pcm.count else { throw IrodoriTTSError.generation("Missing decoder context") }
        if discard > 0 { pcm.removeFirst(discard) }
        let count = spec.outputSamples(latent.nativeSamples, at: sampleRate)
        guard count > 0, count <= pcm.count, pcm.allSatisfy(\.isFinite) else {
            throw IrodoriTTSError.generation("Invalid waveform from Core ML")
        }
        pcm.removeLast(pcm.count - count)
        let metrics = InferenceMetrics(prepare: latent.prepare, adapter: latent.adapter, encode: latent.encode,
                                       duration: latent.duration, sample: latent.sample, decode: StageInterval(from: start),
                                       frames: latent.frames.count, precision: latent.precision,
                                       sampling: latent.sampling, stage3: stage3,
                                       referenceFrames: latent.referenceFrames, historyFrames: latent.prefixFrames)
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
    public let profile: ModelProfile
    private let frontend: Frontend
    private let sampler: Sampler
    private let decoder: Decoder

    public init(_ options: EngineOptions) async throws {
        guard (0...1).contains(options.gpuDecodeFraction),
              options.decoder == .standard || options.gpuDecodeFraction == 0 else {
            throw IrodoriTTSError.generation("Use a GPU decode fraction in 0...1 with the standard decoder only")
        }
        if let width = options.microBatchSize, !(1...8).contains(width) {
            throw IrodoriTTSError.generation("Use a micro-batch size from 1 through 8")
        }
        self.options = options
        guard FileManager.default.isReadableFile(atPath: options.checkpointFile.path) else {
            throw IrodoriTTSError.weights("Missing or unreadable checkpoint at \(options.checkpointFile.path)")
        }
        let directory = options.tokenizerDirectory
        let worker = try Sampler(options)
        try options.decoder.codec.require(worker.config.codec.id)
        let tokenizers: LocalTokenizers
        do { tokenizers = try loadTokenizers(directory, config: worker.config) }
        catch { throw IrodoriTTSError.tokenizer("Cannot load \(directory.path). \(error.localizedDescription)") }
        precision = worker.precision
        profile = worker.config.profile
        sampler = worker
        frontend = Frontend(tokenizers: tokenizers, config: worker.config, options: options)
        decoder = try Decoder(options)
    }

    public func synthesize(_ request: SpeechRequest) async throws -> Speech {
        try request.validate(options)
        return try await renderOne(request)
    }

    /// Generate one v5 pass and retain its latent for the next pass, without a WAV round-trip.
    /// Keep the returned history only as long as needed. Each call replaces the previous segment.
    public func synthesizeSegment(_ request: SpeechRequest, following history: SpeechHistory? = nil)
        async throws -> (speech: Speech, history: SpeechHistory) {
        guard profile.capabilities.supportsContinuation, history == nil || request.continuation == nil else {
            throw IrodoriTTSError.generation("Use v5 with at most one continuation source")
        }
        var single = request
        single.split = .single
        try single.validate(options)
        if let history { try sampler.config.codec.require(history.codecID) }
        let input = try await frontend.prepare(single, following: history)
        let latent = try await sampler.generate(input)
        let speech = try await decoder.render(latent)
        let frames = latent.audible.suffix(sampler.config.maxPrefixFrames)
        return (speech, SpeechHistory(transcript: latent.normalizedText, frames: frames))
    }

    private func renderOne(_ request: SpeechRequest) async throws -> Speech {
        do {
            let input = try await frontend.prepare(request)
            return try await decoder.render(sampler.generate(input))
        } catch let overflow as NeedsSplit {
            return try await renderLong(overflow)
        }
    }

    private func renderLong(_ overflow: NeedsSplit) async throws -> Speech {
        let scale = sampler.config.sampler.durationScale
        var parts = try LongText.parts(overflow.normalized, scale: scale)
        let original = overflow.request
        var anchor: CodecFrames?
        var samples = [Float]()
        var metrics = [InferenceMetrics]()
        let rate = options.decoder.sampleRate
        while metrics.count < parts.count {
            try Task.checkCancellation()
            let index = metrics.count
            var request = original
            request.text = parts[index]
            request.seed = ((original.seed ?? 0) &+ index) & Int.max
            if anchor != nil { request.voice = nil }
            do {
                let prepared = try await frontend.prepare(request, part: parts[index], anchor: anchor)
                let latent = try await sampler.generate(prepared)
                if index == 0 && original.recordings.isEmpty && original.embedding == nil {
                    // Stay in latent space. The first take fixes this candidate's voice.
                    anchor = latent.audible.prefix(sampler.config.referenceFrames)
                }
                let clip = try await decoder.render(latent)
                if index > 0 { samples += repeatElement(Float.zero, count: rate * 3 / 10) }
                samples += clip.samples
                metrics.append(clip.metrics)
            } catch let smaller as NeedsSplit {
                let refined = try LongText.parts(smaller.normalized, scale: scale)
                guard parts.count + refined.count - 1 <= LongText.maxChunks else { throw LongText.tooLong }
                parts.replaceSubrange(index...index, with: refined)
            }
        }
        return Speech(id: original.id, normalizedText: overflow.normalized, samples: samples,
                      sampleRate: rate, metrics: .joined(metrics))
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
                    try await self.renderOne(request)
                }
                try Task.checkCancellation()
                try await emit(index, result)
            }
        }
    }

    private func pipeline(_ requests: [SpeechRequest],
                          emit: @Sendable (Int, Result<Speech, Error>) async throws -> Void) async throws {
        let width = options.samplingLimit(generator: profile.generator, mode: .pipeline)
        let groups = microBatchRanges(requests, limit: width, codec: sampler.config.codec)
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
        try await sampleWithFallback(prepared, grouped: { inputs in
            guard inputs.dropFirst().allSatisfy({ $0.compatible(with: inputs[0]) }) else { return nil }
            return try await self.sampler.generateGroup(inputs, requestedRows: prepared.count)
        }, single: { input in
            try await self.sampler.generate(input, requestedRows: prepared.count)
        })
    }

    private func deliver(_ slots: [Slot], at start: Int,
                         emit: @Sendable (Int, Result<Speech, Error>) async throws -> Void) async throws {
        for (i, slot) in slots.enumerated() {
            let result = try await capture {
                do { return try await self.decoder.render(slot.get()) }
                catch let overflow as NeedsSplit { return try await self.renderLong(overflow) }
            }
            try Task.checkCancellation()
            try await emit(start + i, result)
        }
    }

    package static func releaseCachedMemory() {
        MLX.Memory.clearCache()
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

/// Attribute a failed group to individual rows without replaying cancellation.
func sampleWithFallback<Input: Sendable, Output: Sendable>(
    _ prepared: [Result<Input, Error>],
    grouped: ([Input]) async throws -> [Output]?,
    single: (Input) async throws -> Output
) async throws -> [Result<Output, Error>] {
    let inputs = prepared.compactMap { try? $0.get() }
    if inputs.count > 1, inputs.count == prepared.count,
       case .success(let outputs?) = try await capture({ try await grouped(inputs) }) {
        return outputs.map(Result.success)
    }
    var slots = [Result<Output, Error>]()
    for input in prepared {
        slots.append(try await capture { try await single(input.get()) })
    }
    return slots
}

/// Bound padded work and memory including text, speaker, style and tag CFG replicas.
func canPack(_ frames: [Int], request: SpeechRequest, context: Int = 0) -> Bool {
    guard frames.count > 1 else { return true }
    let branches = 3 + (request.recordings.isEmpty && request.embedding == nil && request.caption == nil && request.voice == nil ? 0 : 1) + (request.style == nil ? 0 : 1)
    let longest = frames.max()!
    let rows = frames.count * branches
    // Before encoding we only know latent lengths. Afterwards also cap padded
    // context KV positions and attention scores per head across guidance copies.
    return longest * 4 <= frames.min()! * 5 && longest * rows <= 3200
        && context * rows <= 6400 && rows * longest * (longest + context) <= 3200 * 768
}

/// Group adjacent lines only. Predicted durations are checked again inside the sampler.
func microBatchRanges(_ requests: [SpeechRequest], limit: Int, codec: CodecSpec = .dacvae) -> [Range<Int>] {
    var groups: [Range<Int>] = []
    var start = 0
    while start < requests.count {
        let first = requests[start]
        var end = start + 1
        while end < min(start + limit, requests.count) {
            let next = requests[end]
            guard first.continuation == nil, next.continuation == nil, next.adapter == first.adapter, (first.seconds == nil) == (next.seconds == nil) else { break }
            if first.seconds != nil {
                let frames = requests[start...end].compactMap { $0.seconds.map { codec.frames(seconds: Double($0)) } }
                if !canPack(frames, request: first) { break }
            }
            end += 1
        }
        groups.append(start..<end)
        start = end
    }
    return groups
}
