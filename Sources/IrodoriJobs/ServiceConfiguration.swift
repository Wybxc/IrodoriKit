import Foundation
import IrodoriKit
import Synchronization

public struct JobIssue: Error, LocalizedError, Sendable {
    public let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

/// Immutable bindings for one service and its output directory.
public struct ServiceConfiguration: Sendable {
    public let engine: EngineOptions
    public let output: URL
    public let mode: BatchMode
    public let speakers: [String: Speaker]
    public let plans: URL?
    /// Effective weight dtype for this service, including before the first render.
    public var precision: String { engine.dtype?.rawValue ?? assets.precision ?? precisionHint }
    private let precisionHint: String
    private final class Inventory: Sendable {
        let cached = Mutex<AssetReport?>(nil)
    }
    private let inventory = Inventory()
    var assets: AssetReport {
        inventory.cached.withLock { cached in
            if let cached { return cached }
            let result = engine.inspect()
            cached = result
            return result
        }
    }
    public let modelRevision: String
    public let tokenizerRevision: String
    public let decoderRevision: String
    public let idleSeconds: Int
    public let queueLimit: Int
    let speakerVersions: [String: String]

    public init(engine: EngineOptions, output: URL, mode: BatchMode = .auto,
                speakers: [String: Speaker] = [:], plans: URL? = nil,
                precision: String = "fp16", modelRevision: String = "local",
                tokenizerRevision: String? = nil, decoderRevision: String = "local",
                idleSeconds: Int = 0, queueLimit: Int = 8) throws {
        guard (0...86400).contains(idleSeconds), (1...128).contains(queueLimit) else {
            throw JobIssue("Expected idleSeconds in 0...86400 and queueLimit in 1...128")
        }
        self.engine = engine
        self.output = output
        self.mode = mode
        self.speakers = speakers
        self.plans = plans?.resolvingSymlinksInPath()
        self.precisionHint = precision
        self.modelRevision = modelRevision
        self.tokenizerRevision = tokenizerRevision ?? modelRevision
        self.decoderRevision = decoderRevision
        self.idleSeconds = idleSeconds
        self.queueLimit = queueLimit
        speakerVersions = try speakers.mapValues { speaker in
            if let version = speaker.version { return version }
            return String(try JobJSON.key(speaker).prefix(12))
        }
    }
}
