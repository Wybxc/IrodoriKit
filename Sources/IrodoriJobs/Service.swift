import Foundation
import IrodoriKit

/// A catalog entry has no residency state. The service reports its single
/// engine slot separately, regardless of whether a default is configured.
public struct ModelSummary: Codable, Sendable {
    public let modelID, revision: String
    public let profile: ModelProfile?
    public let label, precision, issue: String?

    private enum CodingKeys: String, CodingKey {
        case modelID = "model_id"
        case revision, label, precision, issue, profile
    }
}

public struct ModelInfo: Codable, Sendable {
    public let modelID, modelRevision: String
    public let label: String?
    public let precision: String
    public let assets: AssetReport
    public let loaded: Bool

    private enum CodingKeys: String, CodingKey {
        case modelID = "model_id", modelRevision = "model_revision"
        case label, precision, assets, loaded
    }
}

public struct ServiceInfo: Codable, Sendable {
    public let defaultModelID: String?
    public let models: [ModelSummary]
    public let service: ServiceState

    private enum CodingKeys: String, CodingKey {
        case defaultModelID = "default_model_id", models, service
    }
}

public struct ServiceState: Codable, Sendable {
    public let loadedModelID, loadingModelID: String?
    public let adapters, references, embeddings, speakers: [String]
    public let speakerVersions: [String: String]
    public let codecID: CodecID
    public let decoder: String
    public let decoderSource: String
    public let decoderVersion, decoderFingerprint, decoderIssue: String?
    public let gpuDecodeFraction: Double
    public let sampleRate: Int
    public let mode: BatchMode
    public let maxJobItems: Int
    public let jobs, plans, busy, jobStoreBusy: Bool
    public let idleSeconds, queueLimit: Int
    public let activeJobID: String?
    public let queuedJobIDs, blockedJobIDs: [String]

    private enum CodingKeys: String, CodingKey {
        case loadedModelID = "loaded_model_id", loadingModelID = "loading_model_id"
        case adapters, references, embeddings, speakers, decoder, sampleRate, mode, jobs, plans, busy
        case codecID = "codec_id"
        case decoderSource = "decoder_source", decoderVersion = "decoder_version"
        case decoderFingerprint = "decoder_fingerprint", decoderIssue = "decoder_issue"
        case gpuDecodeFraction = "gpu_decode_fraction"
        case speakerVersions = "speaker_versions"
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
    private var loadingID: String?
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
        let catalog = models.summaries()
        let decoder = Result { try options.engine.decoderAssets() }
        let assets = try? decoder.get()
        let issue: String?
        if case .failure(let error) = decoder { issue = error.localizedDescription } else { issue = nil }
        let state = ServiceState(
            loadedModelID: resident?.id, loadingModelID: loadingID,
            adapters: options.engine.adapters.keys.sorted(), references: options.engine.references.keys.sorted(),
            embeddings: options.engine.embeddings.keys.sorted(),
            speakers: options.speakers.keys.sorted(), speakerVersions: options.speakerVersions,
            codecID: options.engine.decoder.codec.id, decoder: options.engine.decoder.rawValue, decoderSource: options.engine.decoderSource,
            decoderVersion: assets?.revision, decoderFingerprint: assets?.fingerprint, decoderIssue: issue,
            gpuDecodeFraction: options.engine.gpuDecodeFraction,
            sampleRate: options.engine.decoder.sampleRate,
            mode: options.mode, maxJobItems: Plans.maxItems, jobs: true, plans: options.plans != nil,
            busy: inline || active != nil, jobStoreBusy: storeBusy, idleSeconds: options.idleSeconds,
            queueLimit: options.queueLimit, activeJobID: active, queuedJobIDs: queue.map(\.id),
            blockedJobIDs: blocked.sorted())
        return ServiceInfo(defaultModelID: models.defaultID, models: catalog, service: state)
    }

    public func info(modelID: String) throws -> ModelInfo {
        let target = try models.inspect(modelID)
        return details(target, assets: target.assets)
    }

    /// Register a trusted checkpoint without reserving or loading an engine.
    /// This is safe while another client is rendering or waiting in the FIFO.
    /// A label is shared display text. Omit it to keep the previous label.
    public func registerModel(at url: URL, revision: String = "local", label: String? = nil) throws -> ModelInfo {
        guard !closing else { throw JobIssue("The service is shutting down") }
        let (target, assets) = try models.register(url, revision: revision, label: label)
        return details(target, assets: assets)
    }

    private func details(_ target: ServiceConfiguration, assets: AssetReport) -> ModelInfo {
        let loaded = resident?.id == target.modelID
        let precision = (loaded ? resident?.engine.precision : nil) ?? target.precision(for: assets)
        return ModelInfo(modelID: target.modelID, modelRevision: target.modelRevision,
                         label: models.labels[target.modelID], precision: precision,
                         assets: assets, loaded: loaded)
    }

    /// Only the current short call or FIFO worker can enter this method.
    /// Registration and catalog queries never participate in engine scheduling.
    private func load(_ target: ServiceConfiguration) async throws -> any SpeechEngine {
        try Task.checkCancellation()
        try target.checkCheckpoint()
        _ = try target.verifiedDecoderID()
        if let resident, resident.id == target.modelID { return resident.engine }
        loadingID = target.modelID
        defer { loadingID = nil }
        do {
            if let issue = target.checkpoint.issue { throw JobIssue(issue) }
            release()
            let engine = try await factory(target.engine)
            try Task.checkCancellation()
            guard !closing else { throw CancellationError() }
            try target.checkCheckpoint()
            resident = (target.modelID, engine)
            return engine
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            throw JobIssue("Cannot load model \(target.modelID): \(error.localizedDescription)")
        }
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
        guard !Task.isCancelled, !inline, active == nil else { return }
        release()
    }

    public func run(_ lines: [Line], mode: BatchMode? = nil, modelID: String? = nil,
                     progress: ProgressSink? = nil) async throws -> BatchResult {
        guard !lines.isEmpty else { throw JobIssue("Expected at least one line") }
        guard !inline, !closing, active == nil else {
            throw JobIssue("The engine is busy. Submit a queued job or retry after it completes.")
        }
        idle?.cancel()
        inline = true
        defer { inline = false; pump() }
        let target = try models.target(modelID)
        let capabilities = target.checkpoint.profile?.capabilities
        let requests = try lines.map { try $0.validated(in: target, capabilities: capabilities) }
        models.remember(target)
        let loaded = try await load(target)
        try Task.checkCancellation()
        let schedule = (mode ?? target.mode).resolved(for: target.engine.decoder, count: lines.count)
        var result = try await render(lines, requests: requests, output: options.output, engine: loaded,
                                schedule: schedule, progress: progress)
        result.modelID = target.modelID
        result.modelRevision = target.modelRevision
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
            models.remember(target)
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
        if let id = request.retryOf {
            let prior = try store.header(id).status
            guard prior.state.finished, prior.failed > 0 else { throw JobIssue("No failed items to retry") }
            let plan = try store.plan(id)
            guard let target = try models.restore(plan) else {
                throw JobIssue("Restore the original configuration for retry_of or submit new takes with parent_job_id")
            }
            // A load failure may leave no event at all for an unrendered take.
            let keep = Set(try JobStore.events(at: store.folder(id)).filter {
                $0.state != .failed || $0.error?.retryable == false
            }.map(\.index))
            var retry = request
            retry.mode = plan.mode
            retry.order = plan.order
            retry.analyze = plan.analyze
            let lines = plan.items.enumerated().compactMap { index, take -> Line? in
                guard !keep.contains(index), take.error?.retryable != false else { return nil }
                var line = take.source
                line.lineID = take.lineID
                line.takeID = take.takeID
                return line
            }
            guard !lines.isEmpty else { throw JobIssue("No retryable items. Submit corrected lines with parent_job_id.") }
            return (try JobPlan(retry, lines: lines, options: target), target)
        }
        if let parent = request.parentJobID { _ = try store.header(parent) }
        let target = try models.target(request.modelID)
        return (try JobPlan(request, lines: request.items ?? [], options: target), target)
    }

    public func submit(_ request: Submission) throws -> JobStatus {
        let disk = try storage()
        if let name = request.requestID, !(1...128).contains(name.utf8.count) {
            throw JobIssue("Expected a request_id of 1...128 bytes")
        }
        let existing = try request.requestID.flatMap { disk.requests[$0] }.map(disk.header)
        let conflict = JobIssue("request_id conflict. Use a new request_id for different input.")
        let input: Submission
        do {
            input = try request.input(in: options.plans)
        } catch let error as Plans.Unavailable {
            guard let existing else { throw error }
            guard let reference = existing.submission?.reference,
                  try JobJSON.key(request) == reference else { throw conflict }
            return try summary(existing.status.jobID, store: disk)
        }
        if let existing {
            let id = existing.status.jobID
            let matches = if let saved = existing.submission {
                try JobJSON.key(input) == saved.input
            } else {
                try disk.plan(id).matchesLegacyInput(input)
            }
            guard matches else { throw conflict }
            return try summary(id, store: disk)
        }

        // Only a new submission reserves capacity and resolves live assets.
        guard queue.count + (active == nil ? 0 : 1) < options.queueLimit else {
            throw JobIssue("Job queue full. Retry this request later.")
        }
        let (plan, target) = try makePlan(input, store: disk)
        let identity = try request.requestID.map { _ in
            SubmissionIdentity(input: try JobJSON.key(input),
                               reference: request.plan == nil ? nil : try JobJSON.key(request))
        }
        let record = try disk.create(plan, requestID: request.requestID, submission: identity)
        models.remember(target)
        queue.append((record.status.jobID, target))
        pump()
        return record.status
    }

    private func pump() {
        guard !closing, !inline, active == nil else { return }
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
            // A file can be replaced between submission and dispatch. Leave
            // the journal intact for recovery with the original checkpoint.
            guard target.matches(work.plan.checkpointStamp) else {
                blocked.insert(id)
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
                if target.matches(work.plan.checkpointStamp) {
                    try work.finish(.failed, store: store, error: failure.details)
                } else {
                    // A replacement during an asynchronous load is the same
                    // recoverable mismatch as one detected before dispatch.
                    work.header.status.state = .queued
                    try store.save(work.header)
                    blocked.insert(id)
                }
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
        for id in Array(waiters.keys) { wake(id) }
        await worker?.value
        store = nil
        release()
    }
}
