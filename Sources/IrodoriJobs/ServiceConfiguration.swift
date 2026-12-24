import Darwin
import Foundation
import IrodoriKit
import Synchronization

public struct JobIssue: Error, LocalizedError, Sendable {
    public let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

/// A cheap check for replacements, including atomically replaced files and
/// retargeted symlinks. The caller's revision remains the logical identity.
struct CheckpointStamp: Codable, Equatable, Sendable {
    let device: dev_t
    let inode: ino_t
    let size: off_t
    let modified, nanoseconds: Int

    init?(_ file: URL) {
        var detail = stat()
        guard stat(file.path, &detail) == 0, detail.st_mode & S_IFMT == S_IFREG else { return nil }
        device = detail.st_dev
        inode = detail.st_ino
        size = detail.st_size
        modified = detail.st_mtimespec.tv_sec
        nanoseconds = detail.st_mtimespec.tv_nsec
    }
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
    public var precision: String { precision(for: checkpoint) }
    func precision(for report: AssetReport) -> String {
        engine.dtype?.rawValue ?? report.precision ?? precisionHint
    }
    // A missing optional voice must not prevent other voices from loading.
    func missingEngineAsset(in report: AssetReport) -> String? {
        report.missing.first { $0.hasPrefix("model/") || $0.hasPrefix(engine.decoder.rawValue + "/") }
    }
    private let precisionHint: String
    private final class Inventory: Sendable {
        let decoder = Mutex<String?>(nil)
        let stamp: Mutex<CheckpointStamp?>
        let header = Mutex<AssetReport?>(nil)
        init(_ file: URL) { stamp = Mutex(CheckpointStamp(file)) }
    }
    private let inventory: Inventory

    // A relocated package retains its identity. Reject in-place swaps after first use.
    func verifiedDecoderID() throws -> String? {
        let id: String?
        if CodecAssets(engine.decoder).manifest(in: engine.codec) != nil {
            let assets = try engine.decoderAssets()
            guard let version = assets.revision, let digest = assets.fingerprint else {
                throw JobIssue("Decoder manifest disappeared")
            }
            id = "irodorikit-dacvae-coreml@\(version):\(digest)"
        } else { id = nil }
        return try inventory.decoder.withLock { original in
            let current = id ?? "local"
            if let original, original != current { throw JobIssue("Decoder changed. Restart the service.") }
            original = current
            return id
        }
    }

    /// Pin the first available regular file. A missing installation can
    /// become available, but an established ID cannot silently change files.
    @discardableResult
    func checkCheckpoint() throws -> CheckpointStamp? {
        let current = CheckpointStamp(engine.checkpointFile)
        return try inventory.stamp.withLock { original in
            if let original, original != current {
                throw JobIssue("Checkpoint changed or disappeared for \(modelID). Restore it or register the replacement with a new revision.")
            }
            original = current
            return current
        }
    }

    func matches(_ expected: CheckpointStamp?) -> Bool {
        do {
            let current = try checkCheckpoint()
            return expected == nil || current == expected
        } catch { return false }
    }

    var checkpoint: AssetReport {
        inventory.header.withLock { cached in
            if let cached { return cached }
            let result = engine.inspectCheckpoint()
            if result.issue == nil && result.missing.isEmpty { cached = result }
            return result
        }
    }
    // The checkpoint stamp covers only the generator. Tokenizer files,
    // graphs and voice assets can disappear independently of that stamp.
    var assets: AssetReport { engine.inspect(using: checkpoint) }

    func checkedAssets(_ operation: String) throws -> AssetReport {
        let report = assets
        if let issue = report.issue { throw JobIssue("\(operation): \(issue)") }
        if let missing = missingEngineAsset(in: report) {
            let hint = missing.hasPrefix("model/") ? "" : " " + DecoderAssets.installHint(for: engine.decoder)
            throw JobIssue("\(operation): missing \(missing)" + hint)
        }
        try checkCheckpoint()
        return report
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
        inventory = Inventory(engine.checkpointFile)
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
