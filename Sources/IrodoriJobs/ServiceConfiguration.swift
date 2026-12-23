import Foundation
import IrodoriKit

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
    public let precision: String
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
        self.precision = precision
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
