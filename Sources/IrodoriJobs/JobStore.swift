import Darwin
import Foundation
import IrodoriKit

private let permissions: [FileAttributeKey: Int] = [.posixPermissions: 0o700]

/// The input digest covers the submitted lines or retry, including explicit
/// choices. A second digest permits an exact replay if a named script is gone.
struct SubmissionIdentity: Codable, Sendable {
    let input: String
    let reference: String?
}

struct JobHeader: Codable, Sendable {
    var schema_version: JobSchemaVersion = .v2
    let created: Double
    var submission: SubmissionIdentity?
    var status: JobStatus
}

/// Only the service actor mutates a store. The advisory lock covers other
/// processes. Offline readers use complete JSONL records and atomic state files.
final class JobStore {
    struct InUse: LocalizedError {
        var errorDescription: String? {
            "Another process owns this job store. Connect to the running service or choose another output directory."
        }
    }
    let root: URL
    private let lock: FileHandle
    // Keep old jobs off the runnable queue while reserving their request IDs.
    private struct Receipt: Decodable {
        struct Status: Decodable { let request_id: String? }
        let schema_version: Int?
        let status: Status
    }
    private var incompatible = Set<String>()
    private(set) var headers = [String: JobHeader]()
    private(set) var requests = [String: String]()

    init(output: URL) throws {
        root = output.appending(path: "jobs", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true, attributes: permissions)
        let fd = open(root.appending(path: ".writer").path,
                      O_CLOEXEC | O_CREAT | O_RDWR | O_EXLOCK | O_NONBLOCK | O_NOFOLLOW, 0o600)
        guard fd >= 0 else {
            if errno == EWOULDBLOCK { throw InUse() }
            throw JobIssue("Cannot open the job store for writing")
        }
        lock = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        for name in try FileManager.default.contentsOfDirectory(atPath: root.path) where Self.isID(name) {
            let file = root.appending(path: name).appending(path: "state.json")
            // A crash before this last atomic write never published a job.
            guard FileManager.default.fileExists(atPath: file.path) else { continue }
            let header: JobHeader
            do { header = try JobJSON.read(JobHeader.self, file) }
            catch {
                let receipt = try JobJSON.read(Receipt.self, file)
                guard receipt.schema_version != JobSchemaVersion.v2.rawValue else { throw error }
                incompatible.insert(name)
                if let request = receipt.status.request_id { requests[request] = name }
                continue
            }
            headers[name] = header
            if let request = header.status.requestID { requests[request] = name }
        }
    }

    static func isID(_ id: String) -> Bool {
        UUID(uuidString: id)?.uuidString == id
    }

    func header(_ id: String) throws -> JobHeader {
        if incompatible.contains(id) { throw JobSchemaVersion.incompatible }
        guard var header = headers[id] else { throw JobIssue("Unknown job_id") }
        if header.status.modelRevision == nil {
            header.status.recoverRevision(in: folder(id))
            headers[id] = header
        }
        return header
    }

    func folder(_ id: String) -> URL { root.appending(path: id, directoryHint: .isDirectory) }

    func plan(_ id: String) throws -> JobPlan {
        _ = try header(id)
        return try JobJSON.read(JobPlan.self, folder(id).appending(path: "plan.json"))
    }

    func save(_ header: JobHeader) throws {
        let id = header.status.jobID
        try JobJSON.write(header, to: folder(id).appending(path: "state.json"))
        headers[id] = header
        if let name = header.status.requestID { requests[name] = id }
    }

    /// A full disk can prevent even the last state file from being updated.
    /// Live readers must still see the failure and stop waiting.
    func recordStorageFailure(_ header: JobHeader) {
        headers[header.status.jobID] = header
        try? save(header)
    }

    func create(_ plan: JobPlan, requestID: String?, submission: SubmissionIdentity?) throws -> JobHeader {
        let id = UUID().uuidString
        let dir = folder(id)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false, attributes: permissions)
        try FileManager.default.createDirectory(at: dir.appending(path: "metrics"),
                                                withIntermediateDirectories: false, attributes: permissions)
        let log = dir.appending(path: "results.jsonl")
        try JobJSON.write(plan, to: dir.appending(path: "plan.json"))
        try Data().write(to: log, options: .withoutOverwriting)
        let decoder = plan.configuration.decoder
        let status = JobStatus(modelID: plan.configuration.modelID, modelRevision: plan.configuration.modelRevision,
                               jobID: id,
                               requestID: requestID, parentJobID: plan.parentJobID,
                               retryOf: plan.retryOf, directory: dir.path, results: log.path,
                               total: plan.items.count, sampleRate: decoder.sampleRate,
                               sampling: plan.sampling, mode: plan.mode.resolved(for: decoder, count: plan.items.count),
                               order: plan.order, state: .queued)
        let header = JobHeader(created: Date().timeIntervalSince1970, submission: submission, status: status)
        try save(header)
        return header
    }

    static func events(at dir: URL, repair: Bool = false) throws -> [JobEvent] {
        let log = dir.appending(path: "results.jsonl")
        let bytes = try Data(contentsOf: log)
        let end = bytes.lastIndex(of: 10).map { $0 + 1 } ?? 0
        let decoder = JSONDecoder()
        let complete = try bytes[..<end].split(separator: 10).map { try decoder.decode(JobEvent.self, from: $0) }
        if repair && end < bytes.count {
            let handle = try FileHandle(forWritingTo: log)
            defer { try? handle.close() }
            try handle.truncate(atOffset: UInt64(end))
        }
        return complete
    }

    static func read(output: URL, query: StatusQuery) throws -> JobStatus {
        try query.validate()
        guard isID(query.jobID) else { throw JobIssue("Invalid job_id") }
        let dir = output.appending(path: "jobs").appending(path: query.jobID)
        var status = try JobJSON.read(JobHeader.self, dir.appending(path: "state.json")).status
        if status.modelRevision == nil { status.recoverRevision(in: dir) }
        let events = try events(at: dir)
        if !status.state.finished { status.recount(events) }
        return try status.page(events, query)
    }
}

extension JobStatus {
    /// Older receipts predate model_revision. Consult the saved plan only
    /// when such a receipt is requested, without changing historical files.
    fileprivate mutating func recoverRevision(in directory: URL) {
        modelRevision = try? JobJSON.read(JobPlan.self, directory.appending(path: "plan.json"))
            .configuration.modelRevision
    }

    mutating func recount(_ events: [JobEvent]) {
        ready = 0
        failed = 0
        cancelled = 0
        hasMore = false
        for event in events { record(event) }
    }
}

private struct ClipDetail: Encodable {
    let schemaVersion = JobSchemaVersion.v2
    let jobID: String
    let index: Int
    let take: Take
    let configuration: JobConfiguration
    let precision: String
    let normalizedText: String
    let sampleRate, frames: Int
    let metrics: InferenceMetrics
    let analysis: ClipAnalysis?

    private enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case index, take, configuration, precision, frames, metrics, analysis
        case jobID = "job_id"
        case normalizedText = "normalized_text"
        case sampleRate = "sample_rate"
    }
}

/// A single writable journal per active job. A record is the commit point:
/// complete WAV and metrics first, then one newline-terminated event.
final class Journal {
    var header: JobHeader
    let plan: JobPlan
    let dir: URL
    private let handle: FileHandle
    private(set) var events: [JobEvent]
    private(set) var done: Set<Int>

    init(_ id: String, store: JobStore) throws {
        header = try store.header(id)
        plan = try store.plan(id)
        dir = store.folder(id)
        events = try JobStore.events(at: dir, repair: true)
        done = Set(events.map(\.index))
        header.status.recount(events)
        handle = try FileHandle(forWritingTo: dir.appending(path: "results.jsonl"))
        try handle.seekToEnd()
    }

    func write(_ index: Int, speech: Speech) throws {
        let stem = String(format: "%04d", index)
        let name = stem + ".wav"
        let take = plan.items[index]
        let detail = ClipDetail(jobID: header.status.jobID, index: index, take: take,
                                configuration: plan.configuration, precision: speech.metrics.precision,
                                normalizedText: speech.normalizedText,
                                sampleRate: speech.sampleRate, frames: speech.samples.count,
                                metrics: speech.metrics,
                                analysis: plan.analyze ? ClipAnalysis(speech, text: speech.normalizedText) : nil)
        try speech.wav().write(to: dir.appending(path: name), options: .atomic)
        try JobJSON.write(detail, to: dir.appending(path: "metrics/\(stem).json"))
        try append(index, state: .ready, name: name, frames: speech.samples.count)
    }

    func append(_ index: Int, state: JobEvent.State, name: String? = nil,
                frames: Int? = nil, error: JobError? = nil) throws {
        let item = plan.items[index]
        let event = JobEvent(seq: events.count + 1, index: index, lineID: item.lineID, takeID: item.takeID,
                             id: item.source.id, state: state, file: name, frames: frames, error: error)
        var bytes = try JobJSON.data(event)
        bytes.append(10)
        try handle.write(contentsOf: bytes)
        done.insert(index)
        events.append(event)
        header.status.record(event)
    }

    func finish(_ state: JobState, store: JobStore, error: JobError? = nil) throws {
        if state == .cancelled {
            for index in plan.items.indices where !done.contains(index) { try append(index, state: .cancelled) }
        }
        try handle.close()
        header.status.state = state
        header.status.error = error
        if state == .failed { header.status.failed = header.status.total - header.status.ready }
        let url = dir.appending(path: "manifest.json")
        header.status.manifest = url.path
        var manifest = header.status
        manifest.events = events.sorted { $0.index < $1.index }
        manifest.nextCursor = events.count
        manifest.hasMore = false
        try JobJSON.write(manifest, to: url)
        try store.save(header)
    }
}
