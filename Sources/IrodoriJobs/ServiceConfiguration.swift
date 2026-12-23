import Foundation
import IrodoriKit
import Synchronization

public struct JobIssue: Error, LocalizedError, Sendable {
    public let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

/// Resolved options for one target. A service can share its output, cast and
/// scheduling policy across several independently inspected targets.
public struct ServiceConfiguration: Sendable {
    public internal(set) var modelID = "default"
    var sourcePath: String?
    public let engine: EngineOptions
    public let output: URL
    public let mode: BatchMode
    public let speakers: [String: Speaker]
    public let plans: URL?
    /// Effective weight dtype for this service, including before the first render.
    public var precision: String { precision(for: assets) }
    func precision(for report: AssetReport) -> String {
        engine.dtype?.rawValue ?? report.precision ?? precisionHint
    }
    // A missing optional voice must not prevent other voices from loading.
    var missingEngineAsset: String? {
        assets.missing.first { $0.hasPrefix("model/") || $0.hasPrefix(engine.decoder.rawValue + "/") }
    }
    private let precisionHint: String
    private final class Inventory: Sendable {
        let cached = Mutex<AssetReport?>(nil)
    }
    private let inventory = Inventory()
    var assets: AssetReport {
        inventory.cached.withLock { cached in
            if let cached { return cached }
            let result = engine.inspect()
            if result.issue == nil && result.missing.isEmpty { cached = result }
            return result
        }
    }
    public let modelRevision: String
    public let tokenizerRevision: String
    public let decoderRevision: String
    public let idleSeconds: Int
    public let queueLimit: Int
    let speakerVersions: [String: String]
    private let tokenizerOverride: String?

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
        tokenizerOverride = tokenizerRevision
        self.tokenizerRevision = tokenizerRevision ?? modelRevision
        self.decoderRevision = decoderRevision
        self.idleSeconds = idleSeconds
        self.queueLimit = queueLimit
        speakerVersions = try speakers.mapValues { speaker in
            if let version = speaker.version { return version }
            return String(try JobJSON.key(speaker).prefix(12))
        }
    }

    func binding(_ id: String, model: URL, revision: String, sourcePath: String? = nil) throws -> Self {
        var options = engine
        options.model = model
        var bound = try Self(engine: options, output: output, mode: mode, speakers: speakers, plans: plans,
                             precision: "unknown", modelRevision: revision, tokenizerRevision: tokenizerOverride,
                             decoderRevision: decoderRevision, idleSeconds: idleSeconds, queueLimit: queueLimit)
        bound.modelID = id
        bound.sourcePath = sourcePath
        return bound
    }
}
