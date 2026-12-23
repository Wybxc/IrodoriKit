import Foundation
import Testing
@testable import IrodoriJobs
@testable import IrodoriKit

private actor FakeSpeechEngine: SpeechEngine {
    nonisolated let precision = "fp16"
    private(set) var rendered = [String]()
    private var failedOnce = false

    func renderValidated(_ requests: [SpeechRequest], mode: BatchMode,
                         emit: @Sendable (Int, Result<Speech, Error>) async throws -> Void) async throws {
        for (i, request) in requests.enumerated() {
            try Task.checkCancellation()
            rendered.append(request.text)
            if request.text == "hold" {
                // A cancellable suspension, independent of device speed.
                try await Task.sleep(for: .seconds(60))
            }
            if request.text == "retry", !failedOnce {
                failedOnce = true
                try await emit(i, .failure(CocoaError(.fileReadNoSuchFile)))
                continue
            }
            let t = StageInterval(from: 0)
            let metrics = InferenceMetrics(prepare: t, adapter: t, encode: t, duration: t,
                                           sample: t, decode: t, frames: 1, precision: precision)
            let speech = Speech(id: request.id, normalizedText: request.text,
                                samples: [0, 0.5, -0.5], sampleRate: 48000, metrics: metrics)
            try await emit(i, .success(speech))
        }
    }
}

private func scratch() throws -> URL {
    let dir = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false)
    return dir
}

private func configuration(_ dir: URL) throws -> ServiceConfiguration {
    try ServiceConfiguration(engine: .init(model: dir, codec: dir), output: dir)
}

private func finished(_ id: String, on service: InferenceService) async throws -> JobStatus {
    var page = try await service.status(.init(id))
    while !page.state.finished {
        page = try await service.status(.init(id, after: page.nextCursor, wait: 5000))
    }
    return try await service.status(.init(id))
}

@Test func speakerDefaultsAndPlanBoundary() throws {
    let dir = try scratch()
    defer { try? FileManager.default.removeItem(at: dir) }
    let host = Speaker(version: "2", adapter: "a", reference: "mic", style: "自然に", seed: 9)
    let engine = EngineOptions(model: dir, codec: dir, adapters: ["a": dir],
                               references: ["mic": dir.appending(path: "mic.wav")], referenceEncoder: dir)
    let config = try ServiceConfiguration(engine: engine, output: dir, speakers: ["host": host], plans: dir)
    let file = dir.appending(path: "a.jsonl")
    try Data("""
        {"line_id":"7","take_id":"A","text":"AI","reading":"エーアイ","speaker":"host","style":"静かに"}
        {"line_id":"7","take_id":"B","text":"別の候補"}
        {"line_id":"8","text":"三番","speaker":"host","voice":"明るい"}
        """.utf8).write(to: file)
    let items = try Plans.read("a.jsonl", in: config.plans)
    let plan = try JobPlan(Submission(order: .adapter), lines: items, options: config)
    let first = plan.items[0]
    #expect(first.source.text == "AI" && first.speakerVersion == "2")
    #expect(first.effective?.text == "エーアイ" && first.effective?.style == "静かに")
    #expect(first.effective?.reference == "mic" && first.effective?.seed == 9)
    #expect(plan.items[2].effective?.reference == nil)
    #expect(plan.pending(excluding: []) == [0, 2, 1])
    #expect(throws: JobIssue.self) { try JobPlan(Submission(), lines: [items[0], items[0]], options: config) }
    try FileManager.default.createSymbolicLink(at: dir.appending(path: "link.jsonl"), withDestinationURL: file)
    for name in ["link.jsonl", "../a.jsonl", file.path, "a.jsonl\0.json"] {
        #expect(throws: JobIssue.self) { try Plans.read(name, in: dir) }
    }
}

@Test func replayFailureIsolationRetryAndSelection() async throws {
    let dir = try scratch()
    defer { try? FileManager.default.removeItem(at: dir) }
    let engine = FakeSpeechEngine()
    let service = InferenceService(try configuration(dir)) { _ in engine }
    let request = Submission(items: [Line(text: "一"), Line(text: "retry"), Line(text: "三")],
                             requestID: "episode", analyze: true)
    let id = try await service.submit(request).jobID
    #expect(try await service.submit(request).jobID == id)
    let result = try await finished(id, on: service)
    #expect(result.state == .completedWithErrors)
    #expect(result.events.map(\.state) == [.ready, .failed, .ready])
    #expect(result.events[1].error?.code == "missing_asset")
    let page = try await service.status(.init(id, limit: 2))
    #expect(page.hasMore && page.nextCursor == 2)
    #expect(try await service.status(.init(id, after: page.nextCursor)).events.map(\.seq) == [3])
    let conflict = Submission(items: [Line(text: "違う")], requestID: "episode")
    await #expect(throws: JobIssue.self) { try await service.submit(conflict) }
    let retry = try await service.submit(Submission(retryOf: id))
    let second = try await finished(retry.jobID, on: service)
    #expect(second.state == .completed && second.events.map(\.lineID) == ["1"])
    #expect(await engine.rendered == ["一", "retry", "三", "retry"])
    await service.shutdown()

    let picks = [Pick(jobID: retry.jobID, lineID: "1", takeID: "A"), Pick(jobID: id, lineID: "0", takeID: "A")]
    let clips = try resolvePicks(picks, output: dir)
    #expect(clips.map(\.lineID) == ["1", "0"])
    for clip in clips {
        #expect(try Data(contentsOf: URL(fileURLWithPath: clip.path)).count == 44 + 2 * clip.frames)
        #expect(FileManager.default.fileExists(atPath: clip.metrics))
    }
    #expect(throws: JobIssue.self) { try resolvePicks(picks + picks, output: dir) }
}

@Test(.timeLimit(.minutes(1)))
func interruptedQueueAndCancellationKeepCommittedClips() async throws {
    let dir = try scratch()
    defer { try? FileManager.default.removeItem(at: dir) }
    let config = try configuration(dir)
    let first = InferenceService(config) { _ in FakeSpeechEngine() }
    let request = Submission(items: [.init(text: "一"), .init(text: "hold"), .init(text: "三")], requestID: "resume")
    let job = try await first.submit(request)
    let other = try await first.submit(.init(items: [.init(text: "別")]))
    #expect(try await first.status(.init(job.jobID, wait: 5000)).ready == 1)
    let engine = FakeSpeechEngine()
    let next = InferenceService(config, recovery: .requestedOnly) { _ in engine }
    try await next.recoverIfAvailable()
    #expect(await next.info().jobStoreBusy)
    await first.shutdown()

    let tail = try FileHandle(forWritingTo: URL(fileURLWithPath: job.results))
    try tail.seekToEnd()
    try tail.write(contentsOf: Data(#"{"seq":2"#.utf8))
    try tail.close()
    let resumed = try await next.status(.init(job.jobID))
    #expect(resumed.ready == 1)
    while await engine.rendered.isEmpty { try Task.checkCancellation(); await Task.yield() }
    let stopped = try await next.cancel(job.jobID)
    #expect(stopped.state == .cancelled && stopped.ready == 1 && stopped.cancelled == 2)
    #expect(await engine.rendered == ["hold"])
    #expect(try InferenceService.offlineStatus(.init(other.jobID), output: dir).state == .queued)
    await next.shutdown()
    let resident = InferenceService(config) { _ in FakeSpeechEngine() }
    #expect(try await resident.submit(request).jobID == job.jobID)
    let events = try await resident.status(.init(job.jobID)).events
    #expect(events.map(\.seq) == [1, 2, 3])
    #expect(events.map(\.state) == [.ready, .cancelled, .cancelled])
    #expect(try await finished(other.jobID, on: resident).state == .completed)
    await resident.shutdown()
}
