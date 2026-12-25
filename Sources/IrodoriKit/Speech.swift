import Foundation

public enum IrodoriRuntime {
    public static let version = "0.7.0-dev"
}

/// Opaque v5 codec frames for the most recent generated segment.
public struct SpeechHistory: Sendable {
    let transcript: String
    let frames: CodecFrames
    public var codecID: CodecID { frames.spec.id }
}

/// An existing recording and its transcript. The request text is only the new part.
public struct AudioContinuation: Codable, Sendable {
    public let audio: String
    public let originalText: String

    public init(audio: String, originalText: String) {
        self.audio = audio
        self.originalText = originalText
    }

    private enum CodingKeys: String, CodingKey {
        case audio
        case originalText = "original_text"
    }
}

/// Mutually exclusive speaker identity. The v4 caption and v5 style stay independent.
public enum VoiceSource: Codable, Equatable, Sendable {
    case recordings([String])
    case embedding(String)
    case description(String)
}

/// An alias is resolved against the engine's startup configuration, never as a client path.
public struct SpeechRequest: Codable, Sendable {
    public var text: String
    public var id: String?
    public var caption: String?
    public var voice: VoiceSource?
    public var style: String?
    public var adapter: String?
    public var split: TextSplit?
    public var continuation: AudioContinuation?
    package var recordings: [String] {
        if case let .recordings(names) = voice { return names }
        return []
    }
    package var embedding: String? {
        if case let .embedding(name) = voice { return name }
        return nil
    }
    var voiceDescription: String? {
        if case let .description(text) = voice { return text }
        return nil
    }
    public var seed: Int?
    public var seconds: Float?

    public init(text: String, id: String? = nil, caption: String? = nil, voice: VoiceSource? = nil, style: String? = nil,
                adapter: String? = nil, continuation: AudioContinuation? = nil, split: TextSplit? = nil,
                seed: Int? = nil, seconds: Float? = nil) {
        self.text = text
        self.id = id
        self.caption = caption
        self.voice = voice
        self.style = style
        self.adapter = adapter
        self.split = split
        self.continuation = continuation
        self.seed = seed
        self.seconds = seconds
    }

    package func validate(_ options: EngineOptions) throws {
        guard !text.irodoriPythonStripped().isEmpty, text.utf8.count <= 196608,
              (caption?.utf8.count ?? 0) <= 4096, (voiceDescription?.utf8.count ?? 0) <= 4096, (style?.utf8.count ?? 0) <= 4096,
              (id?.utf8.count ?? 0) <= 128 else {
            throw IrodoriTTSError.generation("Provide a nonblank transcript up to 196608 bytes, captions up to 4096 bytes and id up to 128 bytes")
        }
        if let adapter, options.adapters[adapter] == nil {
            throw IrodoriTTSError.generation("Unknown adapter alias")
        }
        if let embedding, options.embeddings[embedding] == nil {
            throw IrodoriTTSError.generation("Unknown speaker embedding alias")
        }
        if case .recordings([]) = voice { throw IrodoriTTSError.generation("Expected at least one recording") }
        if let continuation {
            guard !continuation.originalText.irodoriPythonStripped().isEmpty, continuation.originalText.utf8.count <= 16384,
                  options.references[continuation.audio] != nil, options.referenceEncoder != nil else {
                throw IrodoriTTSError.generation("Continuation requires a transcript, a registered recording and an encoder")
            }
        }
        for reference in recordings {
            guard options.references[reference] != nil, options.referenceEncoder != nil else {
                throw IrodoriTTSError.generation("Unknown reference or missing reference encoder")
            }
        }
        if let seconds, !(0.5...60).contains(seconds) {
            throw IrodoriTTSError.generation("seconds must be between 0.5 and 60")
        }
    }
}

public enum BatchMode: String, Codable, Sendable {
    /// Overlap adjacent utterances only when the standard decoder has a successor.
    case auto
    case serial
    case pipeline

    package func resolved(for decoder: AudioDecoder, count: Int) -> BatchMode {
        guard self == .auto else { return self }
        return decoder == .standard && count >= 2 ? .pipeline : .serial
    }
}

/// Floating-point weights in memory. Sampling and normalization can still use FP32.
public enum WeightDType: String, Codable, Sendable {
    case fp16, fp32
}

public struct EngineOptions: Sendable {
    /// A checkpoint directory or an individual upstream safetensors export.
    public var model: URL
    /// Optional local tokenizer directory shared by compatible checkpoints.
    public var tokenizer: URL?
    /// Preserve the checkpoint precision by default.
    public var dtype: WeightDType?
    /// Maximum compatible rows in a pipelined DiT call. Set to 1 for per-line sampling.
    public var microBatchSize: Int?
    public var decoder: AudioDecoder
    /// Fraction of standard Stage 3 to run concurrently on GPU (0...1, rounded to tiles).
    /// Zero keeps the GPU available for sampling. At least one tile stays on the ANE path.
    public var gpuDecodeFraction: Double = 0
    public var codec: URL
    public var adapters: [String: URL]
    public var embeddings: [String: URL]
    public var references: [String: URL]
    public var referenceEncoder: URL?
    /// Opt in to reusing encoded voice conditioning across processes.
    public var referenceCache: URL?
    public var referenceEncoderRevision: String
    package let fileDigests = FileDigests()
    package var decoderSource = "explicit"

    public init(model: URL, codec: URL, decoder: AudioDecoder? = nil,
                adapters: [String: URL] = [:], references: [String: URL] = [:], embeddings: [String: URL] = [:],
                referenceEncoder: URL? = nil,
                referenceCache: URL? = nil, referenceEncoderRevision: String = "local",
                tokenizer: URL? = nil, dtype: WeightDType? = nil) {
        self.model = model
        self.tokenizer = tokenizer
        self.dtype = dtype
        self.decoder = decoder ?? CodecResolver.implementation(in: codec)
        self.codec = codec
        self.adapters = adapters
        self.embeddings = embeddings
        self.references = references
        self.referenceEncoder = referenceEncoder
        self.referenceCache = referenceCache
        self.referenceEncoderRevision = referenceEncoderRevision
    }
}

/// Monotonic seconds since system boot. A stage includes its device synchronization.
public struct StageInterval: Codable, Sendable {
    public let start: Double
    public let end: Double
    public var seconds: Double { end - start }
    init(start: Double, end: Double) { self.start = start; self.end = end }
    init(from start: Double) {
        self.start = start
        end = ProcessInfo.processInfo.systemUptime
    }
}

extension EngineOptions {
    package func samplingLimit(generator: GeneratorKind, mode: BatchMode) -> Int {
        guard mode == .pipeline else { return 1 }
        return microBatchSize ?? (generator == .rf && decoder == .standard ? 2 : 1)
    }
}

/// One successful sampler invocation. Group members share these counters.
public struct SamplingExecution: Codable, Sendable {
    public let requestedRows, actualRows: Int
    public internal(set) var forwardCalls = 0
    public internal(set) var peakBranches = 0

    mutating func recordForward(rows: Int) {
        forwardCalls += 1
        peakBranches = max(peakBranches, rows / actualRows)
    }

    private enum CodingKeys: String, CodingKey {
        case requestedRows = "requested_rows"
        case actualRows = "actual_rows"
        case forwardCalls = "forward_calls"
        case peakBranches = "peak_branches"
    }
}

public struct InferenceMetrics: Codable, Sendable {
    public let prepare: StageInterval
    public let adapter: StageInterval
    public let encode: StageInterval
    public let duration: StageInterval
    public let sample: StageInterval
    public let decode: StageInterval
    public let frames: Int
    public let precision: String
    public internal(set) var sampling: SamplingExecution?
    /// Absent for Fast Decoder and older recordings.
    public internal(set) var stage3: DecoderExecution?
    /// Real intervals for each pass. Outer stage times sum work on a compact timeline.
    public internal(set) var chunks: [InferenceMetrics]?
    public internal(set) var referenceFrames: Int?
    public internal(set) var historyFrames: Int?
}

public struct Speech: Sendable {
    public let id: String?
    /// The exact text passed to the transcript tokenizer after normalization.
    public let normalizedText: String
    public let samples: [Float]
    public let sampleRate: Int
    public let metrics: InferenceMetrics
    public var duration: Double { Double(samples.count) / Double(sampleRate) }

    /// Mono PCM16. Attenuate only when the waveform would clip.
    public func wav() -> Data {
        var data = Data(capacity: 44 + samples.count * 2)
        func ascii(_ text: String) { data.append(contentsOf: text.utf8) }
        func integer<T: FixedWidthInteger>(_ value: T) {
            withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) }
        }
        ascii("RIFF")
        integer(UInt32(36 + samples.count * 2))
        ascii("WAVEfmt ")
        integer(UInt32(16))
        integer(UInt16(1))
        integer(UInt16(1))
        integer(UInt32(sampleRate))
        integer(UInt32(sampleRate * 2))
        integer(UInt16(2))
        integer(UInt16(16))
        ascii("data")
        integer(UInt32(samples.count * 2))
        let gain = 32767 / samples.reduce(Float(1)) { max($0, abs($1)) }
        samples.map { Int16(clamping: Int(($0 * gain).rounded())).littleEndian }
            .withUnsafeBytes { data.append(contentsOf: $0) }
        return data
    }
}
