import Foundation
import IrodoriKit

public struct ServiceInfo: Codable, Sendable {
    public let modelIDs: [String]?
    public let modelID, defaultModelID, loadedModelID, loadingModelID, modelVersion: String?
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
        case modelIDs = "model_ids"
        case modelID = "model_id"
        case defaultModelID = "default_model_id"
        case loadedModelID = "loaded_model_id"
        case loadingModelID = "loading_model_id"
        case modelVersion = "model_version"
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

/// One writer, one resident engine and a bounded FIFO across all connected sessions.
/// The actor releases isolation while devices work or a client waits for events.
public actor InferenceService {
    private var models: ServiceModels
    private var options: ServiceConfiguration { models.base }
    public enum Recovery: Sendable { case allPending, requestedOnly }
    private let recovery: Recovery
    private let factory: @Sendable (EngineOptions) async throws -> any SpeechEngine
    private var resident: (id: String, engine: any SpeechEngine)?
    private var loading: (id: String, task: Task<ServiceInfo, Error>)?
    private var idle: Task<Void, Never>?
    private var inline = false
    private var closing = false
    private var store: JobStore?
    private var storeBusy = false
    private var queue: [(id: String, target: ServiceConfiguration)] = []
    private var blocked = Set<String>()
    private var active: String?
    private var journal: Journal?
    private var worker: Task<Void, Never>?
    private var waiters = [String: [UUID: CheckedContinuation<Void, Never>]]()

    public init(_ configuration: ServiceConfiguration, recovery: Recovery = .allPending) {
        self.init(models: ServiceModels(configuration), recovery: recovery)
    }

    public init(models: ServiceModels, recovery: Recovery = .allPending) {
        self.init(models: models, recovery: recovery) { try await IrodoriEngine($0) }
    }

    init(_ configuration: ServiceConfiguration, recovery: Recovery = .allPending,
         factory: @escaping @Sendable (EngineOptions) async throws -> any SpeechEngine) {
        self.init(models: ServiceModels(configuration), recovery: recovery, factory: factory)
    }

    init(models: ServiceModels, recovery: Recovery = .allPending,
         factory: @escaping @Sendable (EngineOptions) async throws -> any SpeechEngine) {
        self.models = models
        self.recovery = recovery
        self.factory = factory
    }

    public func info() -> ServiceInfo {
        snapshot(models.defaultID.flatMap { try? resolve($0) })
    }

    public func info(modelID: String) throws -> ServiceInfo {
        snapshot(try resolve(modelID))
    }

    private func resolve(_ id: String?) throws -> ServiceConfiguration {
        let target = try models.resolve(id)
        models.remember(target)
        return target
    }

    private func snapshot(_ target: ServiceConfiguration?) -> ServiceInfo {
        let loaded = target != nil && resident?.id == target?.modelID
        let assets = target?.assets
        let precision: String
        if loaded, let resident { precision = resident.engine.precision }
        else if let target, let assets { precision = target.precision(for: assets) }
        else { precision = "unknown" }
        return ServiceInfo(modelIDs: models.ids, modelID: target?.modelID, defaultModelID: models.defaultID,
                  loadedModelID: resident?.id, loadingModelID: loading?.id, modelVersion: assets?.modelVersion,
                  adapters: options.engine.adapters.keys.sorted(), references: options.engine.references.keys.sorted(),
                  speakers: options.speakers.keys.sorted(), speakerVersions: options.speakerVersions,
                  decoder: options.engine.decoder.rawValue,
                  precision: precision,
                  modelRevision: target?.modelRevision ?? "unknown", assets: assets,
                  sampleRate: options.engine.decoder.sampleRate, mode: options.mode,
                  maxJobItems: Plans.maxItems, jobs: true, plans: options.plans != nil, loaded: loaded,
                  busy: inline || active != nil || loading != nil, jobStoreBusy: storeBusy,
                  idleSeconds: options.idleSeconds,
                  queueLimit: options.queueLimit, activeJobID: active, queuedJobIDs: queue.map(\.id),
                  blockedJobIDs: blocked.sorted())
    }

    /// Warming a model never changes the target of another request.
    public func loadModel(_ modelID: String) async throws -> ServiceInfo {
        try await warm(resolve(modelID))
    }

    public func loadModel(at url: URL, revision: String = "local") async throws -> ServiceInfo {
        try await warm(models.local(url, revision: revision))
    }

    private func warm(_ target: ServiceConfiguration) async throws -> ServiceInfo {
        guard !closing else { throw JobIssue("The service is shutting down") }
        if resident?.id == target.modelID {
            if !inline && active == nil { scheduleRelease() }
            return snapshot(target)
        }
        if let loading, loading.id == target.modelID { return try await loading.task.value }
        guard !inline, active == nil, loading == nil else {
            throw JobIssue("The engine is busy. Submit a queued job or load this model after it finishes.")
        }
        if let missing = target.missingEngineAsset {
            throw JobIssue("Cannot load model \(target.modelID): missing \(missing)")
        }
        return try await startLoad(target)
    }

    /// Reserve the slot before the first suspension. Same-target warmups join
    /// this task, even if a queued job initiated the load.
    private func startLoad(_ target: ServiceConfiguration) async throws -> ServiceInfo {
        idle?.cancel()
        let task = Task { try await self.install(target) }
        loading = (target.modelID, task)
        return try await task.value
    }

    private func install(_ target: ServiceConfiguration) async throws -> ServiceInfo {
        defer { loading = nil; pump() }
        do {
            try Task.checkCancellation()
            if let issue = target.assets.issue { throw JobIssue(issue) }
            release()
            let engine = try await factory(target.engine)
            try Task.checkCancellation()
            resident = (target.modelID, engine)
            models.remember(target)
            loading = nil
            return snapshot(target)
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            throw JobIssue("Cannot load model \(target.modelID): \(error.localizedDescription)")
        }
    }

    private func load(_ target: ServiceConfiguration) async throws -> any SpeechEngine {
        if resident?.id != target.modelID { _ = try await startLoad(target) }
        guard let resident, resident.id == target.modelID else { throw CancellationError() }
        return resident.engine
    }

    private func release() {
        guard resident != nil else { return }
        let clearCache = resident?.engine is IrodoriEngine
        resident = nil
        if clearCache { IrodoriEngine.releaseCachedMemory() }
    }

    public static func offlineStatus(_ query: StatusQuery, output: URL) throws -> JobStatus {
        try JobStore.read(output: output, query: query)
    }

    private func scheduleRelease() {
        guard !closing, resident != nil, options.idleSeconds > 0 else { return }
        let seconds = options.idleSeconds
        idle?.cancel()
        idle = Task { [weak self] in
            do { try await Task.sleep(for: .seconds(seconds)) } catch { return }
            await self?.idleElapsed()
        }
    }

    private func idleElapsed() {
        guard !Task.isCancelled, !inline, active == nil, loading == nil else { return }
        release()
    }

    public func run(_ lines: [Line], mode: BatchMode? = nil, modelID: String? = nil,
                     progress: ProgressSink? = nil) async throws -> BatchResult {
        guard !lines.isEmpty else { throw JobIssue("Expected at least one line") }
        guard !inline, !closing, active == nil, loading == nil else {
            throw JobIssue("The engine is busy. Submit a queued job or retry after it completes.")
        }
        idle?.cancel()
        inline = true
        defer { inline = false; pump() }
        let target = try resolve(modelID)
        let requests = try lines.map { line in
            let request = try line.resolve(in: target)
            try request.validate(target.engine)
            return request
        }
        let loaded = try await load(target)
        try Task.checkCancellation()
        let schedule = (mode ?? target.mode).resolved(for: target.engine.decoder, count: lines.count)
        var result = try await render(lines, requests: requests, output: options.output, engine: loaded,
                                schedule: schedule, progress: progress)
        result.modelID = target.modelID
        return result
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
        if let target = try models.restore(plan) {
            queue.append((id, target))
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

    private func makePlan(_ request: Submission, store: JobStore) throws -> (JobPlan, ServiceConfiguration) {
        let alternatives = [request.items != nil, request.plan != nil, request.retryOf != nil]
        guard alternatives.filter({ $0 }).count == 1 else {
            throw JobIssue("Provide exactly one of items, plan or retry_of")
        }
        if let id = request.retryOf {
            guard request.modelID == nil, request.parentJobID == nil, request.mode == nil,
                  request.order == nil, request.analyze == nil else {
                throw JobIssue("retry_of reuses the original settings. For changed takes use parent_job_id.")
            }
            let prior = try store.header(id).status
            guard prior.state.finished, prior.failed > 0 else { throw JobIssue("No failed items to retry") }
            let plan = try store.plan(id)
            guard let target = try models.restore(plan) else {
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
            return (try JobPlan(retry, lines: lines, options: target), target)
        }
        if let parent = request.parentJobID { _ = try store.header(parent) }
        let lines = try request.items ?? Plans.read(request.plan ?? "", in: options.plans)
        let target = try resolve(request.modelID)
        return (try JobPlan(request, lines: lines, options: target), target)
    }

    public func submit(_ request: Submission) throws -> JobStatus {
        let disk = try storage()
        let (plan, target) = try makePlan(request, store: disk)
        var key: String?
        if let name = request.requestID {
            guard (1...128).contains(name.utf8.count) else { throw JobIssue("Expected a request_id of 1...128 bytes") }
            if let id = disk.requests[name] {
                let header = try disk.header(id)
                let legacy = header.status.modelID == nil
                if legacy, try models.restore(disk.plan(id))?.modelID != target.modelID {
                    throw JobIssue("request_id conflict. Cannot identify the original model unambiguously.")
                }
                guard try header.key == plan.requestKey(for: header.schema_version, withoutModelID: legacy) else {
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
        queue.append((record.status.jobID, target))
        pump()
        return record.status
    }

    private func pump() {
        guard !closing, !inline, active == nil, loading == nil else { return }
        guard !queue.isEmpty else { scheduleRelease(); return }
        idle?.cancel()
        let (id, target) = queue.removeFirst()
        active = id
        worker = Task { await self.process(id, target: target) }
    }

    private func process(_ id: String, target: ServiceConfiguration) async {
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
                try await processItems(work, target: target)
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

    private func processItems(_ work: Journal, target: ServiceConfiguration) async throws {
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
            do { loaded = try await load(target) }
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
        if recovery == .requestedOnly, active == nil, !blocked.contains(query.jobID),
           !queue.contains(where: { $0.id == query.jobID }) {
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
            queue.removeAll { $0.id == id }
            blocked.remove(id)
            try Journal(id, store: disk).finish(.cancelled, store: disk)
            wake(id)
        }
        return try disk.header(id).status
    }

    public func shutdown() async {
        closing = true
        idle?.cancel()
        worker?.cancel()
        loading?.task.cancel()
        _ = await loading?.task.result
        for id in Array(waiters.keys) { wake(id) }
        await worker?.value
        store = nil
        release()
    }
}
