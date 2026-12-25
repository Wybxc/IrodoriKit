import Foundation

/// The representation is independent of graph packaging and output rate.
public enum CodecFamily: String, Codable, Sendable { case dacvae }

public struct CodecID: RawRepresentable, Codable, Hashable, Sendable {
    public let rawValue: String
    public init(rawValue: String) { self.rawValue = rawValue }
    public static let dacvae = Self(rawValue: "dacvae-48khz-v1")
}

public struct CodecSpec: Equatable, Sendable {
    public let id: CodecID
    public let family: CodecFamily
    public let latentDimension, sampleRate, hopLength: Int
    public var frameRate: Int { sampleRate / hopLength }

    public static let dacvae = CodecSpec(id: .dacvae, family: .dacvae, latentDimension: 32,
                                        sampleRate: 48_000, hopLength: 1920)

    func frames(samples: Int) -> Int { (samples + hopLength - 1) / hopLength }
    func frames(seconds: Double) -> Int { Int(ceil(seconds * Double(frameRate))) }
    func outputSamples(_ samples: Int, at rate: Int) -> Int {
        (samples * rate + sampleRate / 2) / sampleRate
    }

    func require(_ actual: CodecID) throws {
        guard actual == id else {
            throw IrodoriTTSError.weights("Expected codec \(id.rawValue), got \(actual.rawValue)")
        }
    }
}

/// Contiguous, whole codec frames. Keep frame slicing separate from sample trimming.
struct CodecFrames: Equatable, Sendable {
    let spec: CodecSpec
    let values: [Float]
    var count: Int { values.count / spec.latentDimension }
    var isEmpty: Bool { values.isEmpty }

    init(_ values: [Float], spec: CodecSpec) throws {
        guard values.count.isMultiple(of: spec.latentDimension) else {
            throw IrodoriTTSError.generation("Incomplete codec frame")
        }
        self.values = values
        self.spec = spec
    }

    private init(slice: ArraySlice<Float>, spec: CodecSpec) {
        self.values = Array(slice)
        self.spec = spec
    }

    func prefix(_ frames: Int) -> Self {
        Self(slice: values.prefix(min(frames, count) * spec.latentDimension), spec: spec)
    }

    func suffix(_ frames: Int) -> Self {
        Self(slice: values.suffix(min(frames, count) * spec.latentDimension), spec: spec)
    }
}
