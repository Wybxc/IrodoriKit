import Foundation
import IrodoriKit

package struct Inventory: Codable, Sendable {
    package let adapters, references, speakers: [String]
    package let speaker_versions: [String: String]
    package let decoder, precision, model_revision: String
    package let sampleRate: Int
    package let mode: BatchMode
    package let maxBatch, max_job_items: Int
    package let jobs, plans, loaded, busy, job_store_busy: Bool
    package let connection: String
    package let idle_seconds, queue_limit: Int
    package let active_job_id: String?
    package let queued_job_ids, blocked_job_ids: [String]
}

/// One writer, one engine and a bounded FIFO across all connected sessions.
/// The actor releases isolation while devices work or a client waits for events.
package actor InferenceService {
    package static let shortLimit = 32
    private let options: Options
    private let connection: String
    private var engine: IrodoriEngine?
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

    package init(_ options: Options, connection: String) {
        self.options = options
        self.connection = connection
    }

    package func info() -> Inventory {
        Inventory(adapters: options.engine.adapters.keys.sorted(), references: options.engine.references.keys.sorted(),
                  speakers: options.speakers.keys.sorted(), speaker_versions: options.speakerVersions,
                  decoder: options.engine.decoder.rawValue,
                  precision: engine?.precision ?? options.precision, model_revision: options.revision,
                  sampleRate: options.engine.decoder.sampleRate, mode: options.mode, maxBatch: Self.shortLimit,
                  max_job_items: Plans.maxItems, jobs: true, plans: options.plans != nil, loaded: engine != nil,
                  busy: inline || active != nil, job_store_busy: storeBusy,
                  connection: connection, idle_seconds: options.idleSeconds,
                  queue_limit: options.queueLimit, active_job_id: active, queued_job_ids: queue,
                  blocked_job_ids: blocked.sorted())
    }

    private func load() async throws -> IrodoriEngine {
        if let engine { return engine }
        let loaded = try await IrodoriEngine(options.engine)
        engine = loaded
        return loaded
    }

    private func release() {
        guard engine != nil else { return }
        engine = nil
        IrodoriEngine.releaseCachedMemory()
    }

    package static func offlineStatus(_ query: StatusQuery, output: URL) throws -> JobStatus {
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

    package func run(_ lines: [Line], mode: BatchMode? = nil,
                     progress: ProgressSink? = nil) async throws -> BatchResult {
        guard !lines.isEmpty, connection == "cli" || lines.count <= Self.shortLimit else {
            throw Usage("Expected 1...32 items. Use irodori_submit for longer plans.")
        }
        guard !inline, !closing, active == nil else {
            throw Usage("The engine is busy. Submit a queued job or retry after it completes.")
        }
        idle?.cancel()
        inline = true
        defer { inline = false; pump() }
        let loaded = try await load()
        try Task.checkCancellation()
        return try await render(lines, options: options, engine: loaded, mode: mode ?? options.mode,
                                progress: progress)
    }

    /// An independent stdio session can always use the short tools. When another
    /// process owns the store, keep the session alive and retry on submission.
    package func prepareStdio() throws {
        guard FileManager.default.fileExists(atPath: options.output.appending(path: "jobs").path) else { return }
        do { try startJobs() } catch is JobStore.InUse { storeBusy = true }
    }

    private func recover(_ record: JobHeader, from disk: JobStore) throws {
        let id = record.status.job_id
        guard !record.status.state.finished else { return }
        if record.status.state == .cancelling {
            try Journal(id, store: disk).finish(.cancelled, store: disk)
            return
        }
        let plan = try disk.plan(id)
        let bindings = try Configuration(options: options, lines: plan.items.map(\.source))
        if bindings == plan.configuration {
            queue.append(id)
        } else {
            blocked.insert(id)
        }
    }

    /// Resident services resume their queue. A local CLI invocation only
    /// resumes the requested job. Never start unrelated jobs on local status.
    package func startJobs() throws {
        guard store == nil, !closing else { return }
        let disk: JobStore
        do { disk = try JobStore(output: options.output) }
        catch let error as JobStore.InUse { storeBusy = true; throw error }
        storeBusy = false
        if connection != "cli" {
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
        guard !closing else { throw Usage("The service is shutting down") }
        try startJobs()
        guard let store else { throw Usage("Job store unavailable") }
        return store
    }

    private func makePlan(_ request: Submission, store: JobStore) throws -> JobPlan {
        let alternatives = [request.items != nil, request.plan != nil, request.retry_of != nil]
        guard alternatives.filter({ $0 }).count == 1 else {
            throw Usage("Provide exactly one of items, plan or retry_of")
        }
        if let id = request.retry_of {
            guard request.parent_job_id == nil, request.mode == nil,
                  request.order == nil, request.analyze == nil else {
                throw Usage("retry_of reuses the original settings. For changed takes use parent_job_id.")
            }
            let prior = try store.header(id).status
            guard prior.state.finished, prior.failed > 0 else { throw Usage("No failed items to retry") }
            let plan = try store.plan(id)
            let bindings = try Configuration(options: options, lines: plan.items.map(\.source))
            guard bindings == plan.configuration else {
                throw Usage("Restore the original configuration for retry_of or submit new takes with parent_job_id")
            }
            let keep = Set(try JobStore.events(at: store.folder(id)).filter { $0.state != .failed }.map(\.index))
            var retry = request
            retry.mode = plan.mode
            retry.order = plan.order
            retry.analyze = plan.analyze
            let lines = plan.items.enumerated().compactMap { index, take -> Line? in
                guard !keep.contains(index) else { return nil }
                var line = take.source
                line.line_id = take.line_id
                line.take_id = take.take_id
                return line
            }
            return try JobPlan(retry, lines: lines, options: options)
        }
        if let parent = request.parent_job_id { _ = try store.header(parent) }
        let lines = try request.items ?? Plans.read(request.plan ?? "", in: options.plans)
        return try JobPlan(request, lines: lines, options: options)
    }

    package func submit(_ request: Submission) throws -> JobStatus {
        let disk = try storage()
        let plan = try makePlan(request, store: disk)
        var key: String?
        if let name = request.request_id {
            guard (1...128).contains(name.utf8.count) else { throw Usage("Expected a request_id of 1...128 bytes") }
            key = try JobJSON.key(plan)
            if let id = disk.requests[name] {
                guard try disk.header(id).key == key else {
                    throw Usage("request_id conflict. Use a new request_id for a different plan or revision.")
                }
                return try summary(id, store: disk)
            }
        }
        guard queue.count + (active == nil ? 0 : 1) < options.queueLimit else {
            throw Usage("Job queue full. Retry this request later.")
        }
        let record = try disk.create(plan, requestID: request.request_id, key: key)
        queue.append(record.status.job_id)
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
                let state: JobState = work.header.status.failed == 0 ? .completed : .completed_with_errors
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
                try? store.save(header)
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
                wake(work.header.status.job_id)
                offset += 1
                continue
            }
            var items = [SpeechRequest]()
            let start = offset
            while offset < indices.count, let request = work.plan.items[indices[offset]].effective {
                items.append(request)
                offset += 1
            }
            guard !items.isEmpty else { throw Usage("Incomplete plan snapshot") }
            let loaded: IrodoriEngine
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
            try journal.append(index, state: .failed,
                               error: .init(code: "inference", message: error.localizedDescription, retryable: true))
        }
        wake(journal.header.status.job_id)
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
        let id = query.job_id
        var status = try summary(id, store: store)
        if active == id, let journal { return try status.page(journal.events, query) }
        let events = try JobStore.events(at: store.folder(id))
        if !status.state.finished || status.state == .blocked { status.recount(events) }
        return try status.page(events, query)
    }

    package func status(_ query: StatusQuery) async throws -> JobStatus {
        try query.validate()
        let disk = try storage()
        if connection == "cli", active == nil, !blocked.contains(query.job_id) {
            try recover(disk.header(query.job_id), from: disk)
            pump()
        }
        let first = try page(query, store: disk)
        guard let wait = query.wait_ms, wait > 0, first.events.isEmpty, !first.state.finished else { return first }
        let id = query.job_id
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

    package func cancel(_ id: String) async throws -> JobStatus {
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

    package func shutdown() async {
        closing = true
        idle?.cancel()
        for id in Array(waiters.keys) { wake(id) }
        worker?.cancel()
        await worker?.value
        store = nil
        release()
    }
}
