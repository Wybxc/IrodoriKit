import CryptoKit
import Foundation
import IrodoriKit

public struct StatusQuery: Codable, Sendable {
    public var jobID: String
    public var after, limit, waitMilliseconds: Int?
    public init(_ id: String, after: Int? = nil, limit: Int? = nil, wait: Int? = nil) {
        jobID = id
        self.after = after
        self.limit = limit
        waitMilliseconds = wait
    }

    func validate() throws {
        guard (0...Plans.maxItems).contains(after ?? 0), (1...128).contains(limit ?? 32),
              (0...30000).contains(waitMilliseconds ?? 0) else {
            throw JobIssue("Expected a nonnegative cursor, limit 1...128 and wait_ms 0...30000")
        }
    }

    private enum CodingKeys: String, CodingKey {
        case after, limit
        case jobID = "job_id"
        case waitMilliseconds = "wait_ms"
    }
}

public enum JobState: String, Codable, Sendable {
    case queued, running, cancelling, completed, completedWithErrors = "completed_with_errors", failed, cancelled, blocked

    public var finished: Bool {
        switch self {
        case .queued, .running, .cancelling: false
        case .completed, .completedWithErrors, .failed, .cancelled, .blocked: true
        }
    }
}

public struct JobError: Codable, Sendable {
    public let code: String
    public let message: String
    public let retryable: Bool

    static func inference(_ error: Error) -> Self {
        let message = error.localizedDescription
        if let failure = error as? IrodoriTTSError {
            switch failure {
            case .tokenizer: return .init(code: "invalid_text", message: message, retryable: false)
            case .weights: return .init(code: "invalid_weights", message: message, retryable: false)
            case .generation: break
            }
        }
        if (error as? CocoaError)?.code == .fileReadNoSuchFile {
            return .init(code: "missing_asset", message: message, retryable: true)
        }
        return .init(code: "inference", message: message, retryable: true)
    }
}

public struct JobEvent: Codable, Sendable {
    public internal(set) var schemaVersion: JobSchemaVersion = .v2
    public enum State: String, Codable, Sendable { case ready, failed, cancelled }
    public let seq: Int
    public let index: Int
    public let lineID, takeID: String
    public let id: String?
    public let state: State
    public let file: String?
    public let frames: Int?
    public let error: JobError?

    private enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case seq, index, id, state, file, frames, error
        case lineID = "line_id"
        case takeID = "take_id"
    }
}

public struct JobSampling: Codable, Sendable, Equatable {
    public enum Strategy: String, Codable, Sendable { case independent, grouped }
    public let strategy: Strategy
    public let limit: Int

    init?(options: EngineOptions, generator: GeneratorKind?, mode: BatchMode) {
        guard let generator else { return nil }
        limit = options.samplingLimit(generator: generator, mode: mode)
        strategy = limit > 1 ? .grouped : .independent
    }
}

public struct JobStatus: Codable, Sendable {
    public internal(set) var schemaVersion: JobSchemaVersion = .v2
    public internal(set) var modelID, modelRevision: String?
    public let jobID: String
    public let requestID, parentJobID, retryOf: String?
    public let directory, results: String
    public var manifest: String?
    public let total, sampleRate: Int
    public let sampling: JobSampling?
    public let mode: BatchMode
    public let order: JobOrder
    public var state: JobState
    public var ready = 0, failed = 0, cancelled = 0
    public var error: JobError?
    public var nextCursor = 0
    public var hasMore = false
    public var events = [JobEvent]()

    mutating func record(_ event: JobEvent) {
        hasMore = true
        switch event.state {
        case .ready: ready += 1
        case .failed: failed += 1
        case .cancelled: cancelled += 1
        }
    }

    func page(_ log: [JobEvent], _ query: StatusQuery) throws -> Self {
        let start = query.after ?? 0
        guard start <= log.count else { throw JobIssue("Cursor is beyond the end of this job's event log") }
        let end = min(start + (query.limit ?? 32), log.count)
        var page = self
        page.nextCursor = end
        page.hasMore = end < log.count
        page.events = Array(log[start..<end])
        return page
    }

    private enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case sampling, directory, results, manifest, total, mode, order, state, ready, failed, cancelled, error, events
        case modelID = "model_id"
        case modelRevision = "model_revision"
        case jobID = "job_id"
        case requestID = "request_id"
        case parentJobID = "parent_job_id"
        case retryOf = "retry_of"
        case sampleRate = "sample_rate"
        case nextCursor = "next_cursor"
        case hasMore = "has_more"
    }
}

public struct Take: Codable, Sendable {
    public let lineID, takeID: String
    public let source: Line
    public let speakerVersion: String?
    public let effective: SpeechRequest?
    public let error: JobError?

    init(_ line: Line, at index: Int, options: ServiceConfiguration, capabilities: ModelCapabilities?) {
        source = line
        lineID = line.lineID ?? line.id ?? String(index)
        takeID = line.takeID ?? "A"
        speakerVersion = line.speaker.flatMap { options.speakerVersions[$0] }
        do {
            effective = try line.validated(in: options, capabilities: capabilities)
            error = nil
        } catch {
            self.error = JobError(code: "invalid_item", message: error.localizedDescription, retryable: false)
            effective = nil
        }
    }

    private enum CodingKeys: String, CodingKey {
        case source, effective, error
        case lineID = "line_id"
        case takeID = "take_id"
        case speakerVersion = "speaker_version"
    }
}

public struct JobConfiguration: Codable, Sendable, Equatable {
    public internal(set) var modelID, modelVersion: String?
    public let generator: GeneratorKind?
    public let samplingSteps: Int?
    public let modelRevision, precision: String
    public internal(set) var storagePrecision: String?
    public let decoder: AudioDecoder
    public let bindings: String
    public internal(set) var revisions: AssetRevisions?

    init(options: ServiceConfiguration, lines: [Line]) throws {
        modelID = options.modelID
        let report = options.checkpoint
        modelVersion = report.profile.map { String($0.family.rawValue) }
        generator = report.profile?.generator
        samplingSteps = report.profile?.samplingSteps
        modelRevision = options.modelRevision
        precision = options.precision(for: report)
        storagePrecision = report.precision
        decoder = options.engine.decoder
        // Retain the original path binding for unversioned jobs.
        var files = [String: URL]()
        var aliases = [String: String]()
        let engine = options.engine
        aliases["model"] = engine.model.standardizedFileURL.path
        let tokenizer = engine.tokenizerDirectory
        if tokenizer.standardizedFileURL != engine.model.appending(path: "tokenizer").standardizedFileURL {
            aliases["tokenizer"] = tokenizer.standardizedFileURL.path
        }
        let decoderID = try options.verifiedDecoderID()
        aliases["codec"] = decoderID ?? engine.codec.standardizedFileURL.path
        if engine.gpuDecodeFraction > 0 { aliases["gpu-decode"] = String(engine.gpuDecodeFraction) }
        if let width = engine.microBatchSize { aliases["micro-batch"] = String(width) }
        for line in lines {
            let speaker = line.speaker.flatMap { options.speakers[$0] }
            if let name = line.speaker, let speaker, aliases["speaker/" + name] == nil {
                aliases["speaker/" + name] = try JobJSON.key(speaker)
            }
            if let name = line.adapter ?? speaker?.adapter {
                let folder = engine.adapters[name]
                aliases["adapter/" + name] = folder?.standardizedFileURL.path
                files["adapter/\(name)/config"] = folder?.appending(path: "adapter_config.json")
                files["adapter/\(name)/weights"] = folder?.appending(path: "adapter_model.safetensors")
            }
            guard let request = try? line.resolve(in: options) else { continue }
            if let name = request.embedding {
                aliases["embedding/" + name] = engine.embeddings[name]?.standardizedFileURL.path
                files["embedding/" + name] = engine.embeddings[name]
            }
            for name in request.recordings + (request.continuation.map { [$0.audio] } ?? []) {
                aliases["reference/" + name] = engine.references[name]?.standardizedFileURL.path
                aliases["encoder"] = engine.referenceEncoder?.standardizedFileURL.path
                files["reference/" + name] = engine.references[name]
            }
        }
        bindings = try JobJSON.key(aliases)
        revisions = AssetRevisions(options, decoderID: decoderID, files: files, usesEncoder: aliases["encoder"] != nil)
    }

    func matches(_ current: Self) -> Bool {
        guard modelID == nil || modelID == current.modelID,
              modelVersion == nil || modelVersion == current.modelVersion,
              generator == nil || generator == current.generator,
              samplingSteps == nil || samplingSteps == current.samplingSteps,
              modelRevision == current.modelRevision, precision == current.precision,
              storagePrecision == nil || storagePrecision == current.storagePrecision,
              decoder == current.decoder, bindings == current.bindings else { return false }
        guard let revisions else { return true }
        return current.revisions.map(revisions.matches) ?? false
    }

    private enum CodingKeys: String, CodingKey {
        case precision, decoder, bindings, revisions
        case modelID = "model_id"
        case modelVersion = "model_version"
        case generator
        case samplingSteps = "sampling_steps"
        case storagePrecision = "storage_precision"
        case modelRevision = "model_revision"
    }
}

public struct JobPlan: Codable, Sendable {
    public internal(set) var schemaVersion: JobSchemaVersion = .v2
    public internal(set) var configuration: JobConfiguration
    // Only path registrations need a locator. Keep it out of receipts and clip metadata.
    var modelPath: String?
    var checkpointStamp: CheckpointStamp?
    public let sampling: JobSampling?
    public let mode: BatchMode
    public let order: JobOrder
    public let analyze: Bool
    public let parentJobID, retryOf: String?
    public let items: [Take]

    init(_ request: Submission, lines: [Line], options: ServiceConfiguration) throws {
        guard (1...Plans.maxItems).contains(lines.count) else { throw JobIssue("Expected 1...4096 items") }
        configuration = try JobConfiguration(options: options, lines: lines)
        modelPath = options.sourcePath
        checkpointStamp = try options.checkCheckpoint()
        mode = request.mode ?? options.mode
        order = request.order ?? .input
        analyze = request.analyze ?? false
        parentJobID = request.parentJobID
        retryOf = request.retryOf
        var identities = Set<[String]>()
        let checkpoint = options.checkpoint
        sampling = JobSampling(options: options.engine, generator: checkpoint.profile?.generator,
                               mode: mode.resolved(for: options.engine.decoder, count: lines.count))
        let capabilities = checkpoint.profile?.capabilities
        items = try lines.enumerated().map { index, line in
            let item = Take(line, at: index, options: options, capabilities: capabilities)
            let key = [item.lineID, item.takeID]
            guard key.allSatisfy({ !$0.isEmpty && $0.utf8.count <= 128 }),
                  identities.insert(key).inserted else {
                throw JobIssue("Each (line_id, take_id) pair must be unique and nonempty, up to 128 bytes each")
            }
            return item
        }
    }

    /// Read the immutable plan without opening a writer or loading the engine.
    public static func read(jobID: String, output: URL) throws -> Self {
        guard JobStore.isID(jobID) else { throw JobIssue("Invalid job_id") }
        return try JobJSON.read(Self.self, output.appending(path: "jobs/\(jobID)/plan.json"))
    }

    /// Older headers only fingerprinted the resolved plan. Compare its saved
    /// source fields, without reconstructing it from today's installation.
    func matchesLegacyInput(_ input: Submission) throws -> Bool {
        guard input.retryOf == retryOf else { return false }
        if retryOf != nil { return true }
        guard input.parentJobID == parentJobID, input.order == order, input.analyze == analyze,
              input.modelID == nil || input.modelID == configuration.modelID,
              input.mode == nil || input.mode == mode else { return false }
        return try JobJSON.key(input.items) == JobJSON.key(items.map(\.source))
    }

    func pending(excluding completed: Set<Int>) -> [Int] {
        let pending = items.indices.filter { !completed.contains($0) }
        guard order == .adapter else { return pending }
        // Keep both groups and their members in order of first appearance.
        var positions = [String: Int]()
        var groups = [[Int]]()
        for index in pending {
            let key = items[index].effective?.adapter ?? ""
            if let position = positions[key] {
                groups[position].append(index)
            } else {
                positions[key] = groups.count
                groups.append([index])
            }
        }
        return groups.flatMap { $0 }
    }

    private enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case configuration, sampling, mode, order, analyze, items
        case modelPath = "model_path"
        case checkpointStamp = "checkpoint_stamp"
        case parentJobID = "parent_job_id"
        case retryOf = "retry_of"
    }
}

enum JobJSON {
    static func data(_ value: some Encodable) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        return try encoder.encode(value)
    }

    static func key(_ value: some Encodable) throws -> String {
        SHA256.hash(data: try data(value)).map { String(format: "%02x", $0) }.joined()
    }

    static func write(_ value: some Encodable, to url: URL) throws {
        try data(value).write(to: url, options: .atomic)
    }

    static func read<T: Decodable>(_ type: T.Type, _ url: URL) throws -> T {
        do { return try JSONDecoder().decode(type, from: Data(contentsOf: url)) }
        catch DecodingError.keyNotFound(let key, _) where key.stringValue == "schema_version" {
            throw JobSchemaVersion.incompatible
        }
    }
}
