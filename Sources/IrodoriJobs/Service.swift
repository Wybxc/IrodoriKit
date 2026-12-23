import Foundation
import IrodoriKit

public struct ServiceInfo: Codable, Sendable {
    public let adapters, references, speakers: [String]
    public let speakerVersions: [String: String]
    public let decoder, precision, modelRevision: String
    public let assets: AssetReport?
    public let sampleRate: Int
    public let mode: BatchMode
    public let maxJobItems: Int
    public let jobs, plans, loaded, busy, jobStoreBusy: Bool
    public let idleSeconds, queueLimit: Int
    public let activeJobID: String?
    public let queuedJobIDs, blockedJobIDs: [String]

    private enum CodingKeys: String, CodingKey {
        case adapters, references, speakers, decoder, precision, assets, sampleRate, mode, jobs, plans, loaded, busy
        case speakerVersions = "speaker_versions"
        case modelRevision = "model_revision"
        case maxJobItems = "max_job_items"
        case jobStoreBusy = "job_store_busy"
        case idleSeconds = "idle_seconds"
        case queueLimit = "queue_limit"
        case activeJobID = "active_job_id"
        case queuedJobIDs = "queued_job_ids"
        case blockedJobIDs = "blocked_job_ids"
    }
}

/// Narrow internal seam for exercising the journal without loading model weights.
protocol SpeechEngine: Sendable {
    var precision: String { get }
    func renderValidated(_ requests: [SpeechRequest], mode: BatchMode,
                         emit: @Sendable (Int, Result<Speech, Error>) async throws -> Void) async throws
}

extension IrodoriEngine: SpeechEngine {}

/// One writer, one engine and a bounded FIFO across all connected sessions.
/// The actor releases isolation while devices work or a client waits for events.
public actor InferenceService {
    private let options: ServiceConfiguration
    public enum Recovery: Sendable { case allPending, requestedOnly }
    private let recovery: Recovery
    private let factory: @Sendable (EngineOptions) async throws -> any SpeechEngine
    private var engine: (any SpeechEngine)?
    private lazy var assets = options.engine.inspect()
    private var idle: Task<Void, Never>?
    private var inline = false
    private var closing = false
    private var store: JobStore?
    private var storeBusy = false
    private var queue = [String]()
    private var blocked = Set<String>()
    private var active: String?
    private var journal: Journal?
    private var worker: Task<Void, Never>?
    private var waiters = [String: [UUID: CheckedContinuation<Void, Never>]]()

    public init(_ configuration: ServiceConfiguration, recovery: Recovery = .allPending) {
        self.init(configuration, recovery: recovery) { try await IrodoriEngine($0) }
    }

    init(_ configuration: ServiceConfiguration, recovery: Recovery = .allPending,
         factory: @escaping @Sendable (EngineOptions) async throws -> any SpeechEngine) {
        self.options = configuration
        self.recovery = recovery
        self.factory = factory
    }

    public func info() -> ServiceInfo {
        ServiceInfo(adapters: options.engine.adapters.keys.sorted(), references: options.engine.references.keys.sorted(),
                  speakers: options.speakers.keys.sorted(), speakerVersions: options.speakerVersions,
                  decoder: options.engine.decoder.rawValue,
                  precision: engine?.precision ?? options.precision, modelRevision: options.modelRevision,
                  assets: assets,
                  sampleRate: options.engine.decoder.sampleRate, mode: options.mode,
                  maxJobItems: Plans.maxItems, jobs: true, plans: options.plans != nil, loaded: engine != nil,
                  busy: inline || active != nil, jobStoreBusy: storeBusy,
                  idleSeconds: options.idleSeconds,
                  queueLimit: options.queueLimit, activeJobID: active, queuedJobIDs: queue,
                  blockedJobIDs: blocked.sorted())
    }

    private func load() async throws -> any SpeechEngine {
        if let engine { return engine }
        let loaded = try await factory(options.engine)
        engine = loaded
        return loaded
    }

    private func release() {
        guard engine != nil else { return }
        let clearCache = engine is IrodoriEngine
        engine = nil
        if clearCache { IrodoriEngine.releaseCachedMemory() }
    }

    public static func offlineStatus(_ query: StatusQuery, output: URL) throws -> JobStatus {
        try JobStore.read(output: output, query: query)
    }

    private func scheduleRelease() {
        guard !closing, engine != nil, options.idleSeconds > 0 else { return }
        let seconds = options.idleSeconds
        idle?.cancel()
        idle = Task { [weak self] in
            do { try await Task.sleep(for: .seconds(seconds)) } catch { return }
            await self?.idleElapsed()
        }
    }

    private func idleElapsed() {
        guard !Task.isCancelled, !inline, active == nil else { return }
        release()
    }

    public func run(_ lines: [Line], mode: BatchMode? = nil,
                     progress: ProgressSink? = nil) async throws -> BatchResult {
        guard !lines.isEmpty else { throw JobIssue("Expected at least one line") }
        guard !inline, !closing, active == nil else {
            throw JobIssue("The engine is busy. Submit a queued job or retry after it completes.")
        }
        idle?.cancel()
        inline = true
        defer { inline = false; pump() }
        let requests = try lines.map { line in
            let request = try line.resolve(in: options)
            try request.validate(options.engine)
            return request
        }
        let loaded = try await load()
        try Task.checkCancellation()
        let schedule = (mode ?? options.mode).resolved(for: options.engine.decoder, count: lines.count)
        return try await render(lines, requests: requests, output: options.output, engine: loaded,
                                schedule: schedule, progress: progress)
    }

    /// Recover existing work if possible. A busy store still allows one-off synthesis.
    public func recoverIfAvailable() throws {
        guard FileManager.default.fileExists(atPath: options.output.appending(path: "jobs").path) else { return }
        do { try startJobs() } catch is JobStore.InUse { storeBusy = true }
    }

    private func recover(_ record: JobHeader, from disk: JobStore) throws {
        let id = record.status.jobID
        guard !record.status.state.finished else { return }
        if record.status.state == .cancelling {
            try Journal(id, store: disk).finish(.cancelled, store: disk)
            return
        }
        let plan = try disk.plan(id)
        let bindings = try JobConfiguration(options: options, lines: plan.items.map(\.source))
        if plan.configuration.matches(bindings) {
            queue.append(id)
        } else {
            blocked.insert(id)
        }
    }

    /// Open the writer and resume work according to the recovery policy.
    public func startJobs() throws {
        guard store == nil, !closing else { return }
        let disk: JobStore
        do { disk = try JobStore(output: options.output) }
        catch let error as JobStore.InUse { storeBusy = true; throw error }
        storeBusy = false
        if recovery == .allPending {
            queue.removeAll()
            blocked.removeAll()
            for record in disk.headers.values.sorted(by: { $0.created < $1.created }) {
                try recover(record, from: disk)
            }
        }
        store = disk
        pump()
    }

    private func storage() throws -> JobStore {
        guard !closing else { throw JobIssue("The service is shutting down") }
        try startJobs()
        guard let store else { throw JobIssue("Job store unavailable") }
        return store
    }

    private func makePlan(_ request: Submission, store: JobStore) throws -> JobPlan {
        let alternatives = [request.items != nil, request.plan != nil, request.retryOf != nil]
        guard alternatives.filter({ $0 }).count == 1 else {
            throw JobIssue("Provide exactly one of items, plan or retry_of")
        }
        if let id = request.retryOf {
            guard request.parentJobID == nil, request.mode == nil,
                  request.order == nil, request.analyze == nil else {
                throw JobIssue("retry_of reuses the original settings. For changed takes use parent_job_id.")
            }
            let prior = try store.header(id).status
            guard prior.state.finished, prior.failed > 0 else { throw JobIssue("No failed items to retry") }
            let plan = try store.plan(id)
            let bindings = try JobConfiguration(options: options, lines: plan.items.map(\.source))
            guard plan.configuration.matches(bindings) else {
                throw JobIssue("Restore the original configuration for retry_of or submit new takes with parent_job_id")
            }
            let keep = Set(try JobStore.events(at: store.folder(id)).filter { $0.state != .failed }.map(\.index))
            var retry = request
            retry.mode = plan.mode
            retry.order = plan.order
            retry.analyze = plan.analyze
            let lines = plan.items.enumerated().compactMap { index, take -> Line? in
                guard !keep.contains(index) else { return nil }
                var line = take.source
                line.lineID = take.lineID
                line.takeID = take.takeID
                return line
            }
            return try JobPlan(retry, lines: lines, options: options)
        }
        if let parent = request.parentJobID { _ = try store.header(parent) }
        let lines = try request.items ?? Plans.read(request.plan ?? "", in: options.plans)
        return try JobPlan(request, lines: lines, options: options)
    }

    public func submit(_ request: Submission) throws -> JobStatus {
        let disk = try storage()
        let plan = try makePlan(request, store: disk)
        var key: String?
        if let name = request.requestID {
            guard (1...128).contains(name.utf8.count) else { throw JobIssue("Expected a request_id of 1...128 bytes") }
            if let id = disk.requests[name] {
                let header = try disk.header(id)
                guard try header.key == plan.requestKey(for: header.schema_version) else {
                    throw JobIssue("request_id conflict. Use a new request_id for a different plan or revision.")
                }
                return try summary(id, store: disk)
            }
            key = try plan.requestKey()
        }
        guard queue.count + (active == nil ? 0 : 1) < options.queueLimit else {
            throw JobIssue("Job queue full. Retry this request later.")
        }
        let record = try disk.create(plan, requestID: request.requestID, key: key)
        queue.append(record.status.jobID)
        pump()
        return record.status
    }

    private func pump() {
        guard !closing, !inline, active == nil else { return }
        guard !queue.isEmpty else { scheduleRelease(); return }
        idle?.cancel()
        let id = queue.removeFirst()
        active = id
        worker = Task { await self.process(id) }
    }

    private func process(_ id: String) async {
        defer {
            active = nil
            journal = nil
            worker = nil
            wake(id)
            pump()
        }
        guard let store else { return }
        do {
            let work = try Journal(id, store: store)
            journal = work
            if work.header.status.state == .cancelling {
                try work.finish(.cancelled, store: store)
                return
            }
            work.header.status.state = .running
            try store.save(work.header)
            do {
                try await processItems(work)
                try Task.checkCancellation()
                let state: JobState = work.header.status.failed == 0 ? .completed : .completedWithErrors
                try work.finish(state, store: store)
            } catch is CancellationError {
                if work.header.status.state == .cancelling {
                    try work.finish(.cancelled, store: store)
                } else {
                    work.header.status.state = .queued
                    try store.save(work.header)
                }
            } catch let failure as EngineLoadError {
                try work.finish(.failed, store: store, error: failure.details)
            }
        } catch {
            // Never discard an already committed clip on filesystem failure.
            if var header = try? store.header(id) {
                if let journal { header.status.recount(journal.events) }
                header.status.state = .failed
                header.status.failed = header.status.total - header.status.ready
                header.status.error = JobError(code: "storage", message: error.localizedDescription, retryable: true)
                store.recordStorageFailure(header)
            }
        }
    }

    private struct EngineLoadError: Error {
        let details: JobError
    }

    private func processItems(_ work: Journal) async throws {
        let indices = work.plan.pending(excluding: work.done)
        var offset = 0
        while offset < indices.count {
            try Task.checkCancellation()
            let index = indices[offset]
            if let problem = work.plan.items[index].error {
                try work.append(index, state: .failed, error: problem)
                wake(work.header.status.jobID)
                offset += 1
                continue
            }
            var items = [SpeechRequest]()
            let start = offset
            while offset < indices.count, let request = work.plan.items[indices[offset]].effective {
                items.append(request)
                offset += 1
            }
            guard !items.isEmpty else { throw JobIssue("Incomplete plan snapshot") }
            let loaded: any SpeechEngine
            do { loaded = try await load() }
            catch {
                try Task.checkCancellation()
                throw EngineLoadError(details: JobError(code: "model_load", message: error.localizedDescription,
                                                        retryable: true))
            }
            try await loaded.renderValidated(items, mode: work.header.status.mode) { i, result in
                try await self.commit(indices[start + i], result)
            }
        }
    }

    private func commit(_ index: Int, _ result: Result<Speech, Error>) throws {
        try Task.checkCancellation()
        guard let journal else { throw CancellationError() }
        switch result {
        case .success(let speech):
            try journal.write(index, speech: speech)
        case .failure(let error):
            try journal.append(index, state: .failed, error: .inference(error))
        }
        wake(journal.header.status.jobID)
    }

    private func summary(_ id: String, store: JobStore) throws -> JobStatus {
        if active == id, let journal { return journal.header.status }
        var status = try store.header(id).status
        if blocked.contains(id) {
            status.state = .blocked
            status.error = .init(code: "configuration", message: "Restart with the original model and speaker bindings",
                                 retryable: true)
        }
        return status
    }

    private func page(_ query: StatusQuery, store: JobStore) throws -> JobStatus {
        let id = query.jobID
        var status = try summary(id, store: store)
        if active == id, let journal { return try status.page(journal.events, query) }
        let events = try JobStore.events(at: store.folder(id))
        if !status.state.finished || status.state == .blocked { status.recount(events) }
        return try status.page(events, query)
    }

    public func status(_ query: StatusQuery) async throws -> JobStatus {
        try query.validate()
        let disk = try storage()
        if recovery == .requestedOnly, active == nil, !blocked.contains(query.jobID) {
            try recover(disk.header(query.jobID), from: disk)
            pump()
        }
        let first = try page(query, store: disk)
        guard let wait = query.waitMilliseconds, wait > 0, first.events.isEmpty, !first.state.finished else { return first }
        let id = query.jobID
        let token = UUID()
        let timer = Task {
            do { try await Task.sleep(for: .milliseconds(wait)) } catch { return }
            self.wake(id, token: token)
        }
        defer { timer.cancel() }
        await withTaskCancellationHandler {
            await withCheckedContinuation { continuation in
                waiters[id, default: [:]][token] = continuation
            }
        } onCancel: {
            Task { await self.wake(id, token: token) }
        }
        try Task.checkCancellation()
        return try page(query, store: disk)
    }

    private func wake(_ id: String, token: UUID? = nil) {
        if let token {
            waiters[id]?.removeValue(forKey: token)?.resume()
            if waiters[id]?.isEmpty == true { waiters.removeValue(forKey: id) }
        } else if let clients = waiters.removeValue(forKey: id) {
            for client in clients.values { client.resume() }
        }
    }

    public func cancel(_ id: String) async throws -> JobStatus {
        let disk = try storage()
        var header = try disk.header(id)
        if header.status.state.finished { return header.status }
        header.status.state = .cancelling
        try disk.save(header)
        if active == id {
            journal?.header.status.state = .cancelling
            worker?.cancel()
            await worker?.value
        } else {
            queue.removeAll { $0 == id }
            blocked.remove(id)
            try Journal(id, store: disk).finish(.cancelled, store: disk)
            wake(id)
        }
        return try disk.header(id).status
    }

    public func shutdown() async {
        closing = true
        idle?.cancel()
        for id in Array(waiters.keys) { wake(id) }
        worker?.cancel()
        await worker?.value
        store = nil
        release()
    }
}
