import Foundation
import IrodoriKit
import Testing
@testable import IrodoriCommand

private func scratch() throws -> URL {
    let dir = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false)
    return dir
}

private func ended(_ id: String, service: InferenceService) async throws -> JobStatus {
    var page = try await service.status(.init(id))
    while !page.state.finished {
        page = try await service.status(.init(id, after: page.next_cursor, wait: 5000))
    }
    return try await service.status(.init(id))
}

@Test func planBoundariesAndDefaults() throws {
    let dir = try scratch()
    defer { try? FileManager.default.removeItem(at: dir) }
    let roles = dir.appending(path: "voices.json")
    try Data(#"{"host":{"version":"2","adapter":"alpha","reference":"mic","style":"自然","seed":9}}"#.utf8)
        .write(to: roles)
    let options = try Options(["--speakers", roles.path, "--plans", dir.path, "--adapter", "alpha=one",
                               "--reference", "mic=recording.wav"])
    let file = dir.appending(path: "a.jsonl")
    try Data("""
        {"line_id":"7","take_id":"A","text":"AI","reading":"エーアイ","speaker":"host","style":"静かに"}

        {"line_id":"7","take_id":"B","text":"別の候補","seed":1}
        {"line_id":"8","text":"三番","adapter":"alpha"}
        """.utf8).write(to: file)
    let items = try Plans.read("a.jsonl", in: options.plans)
    var request = Submission()
    request.order = .adapter
    let plan = try JobPlan(request, lines: items, options: options)
    #expect(plan.items[0].source.text == "AI")
    #expect(plan.items[0].effective?.text == "エーアイ")
    #expect(plan.items[0].effective?.seed == 9)
    #expect(plan.items[0].effective?.style == "静かに")
    #expect(plan.items[0].effective?.reference == "mic")
    #expect(plan.items[0].speaker_version == "2")
    #expect(plan.pending(excluding: []) == [0, 2, 1])
    #expect(plan.pending(excluding: [0]) == [1, 2])
    #expect(throws: Usage.self) { try JobPlan(request, lines: [items[0], items[0]], options: options) }
    try FileManager.default.createSymbolicLink(at: dir.appending(path: "link.jsonl"), withDestinationURL: file)
    for name in ["link.jsonl", "x/../a.jsonl", file.path, "../a.jsonl", "a.jsonl\0.json"] {
        #expect(throws: Usage.self) { try Plans.read(name, in: dir) }
    }
    #expect(throws: Usage.self) { try Plans.read("a.jsonl", in: nil) }
    #expect(try Plans.decode(Data(#"[{"text":"一"}]"#.utf8)).count == 1)
}

@Test func jobHistoryAndInvalidItemsDoNotRequireModels() async throws {
    let dir = try scratch()
    defer { try? FileManager.default.removeItem(at: dir) }
    let options = try Options(["--models", dir.path, "--output", dir.path])
    let service = InferenceService(options, connection: "stdio")
    var line = Line(text: "失敗")
    line.speaker = "missing"
    var request = Submission()
    request.request_id = "sample"
    request.items = [line, line]
    let receipt = try await service.submit(request)
    let id = receipt.job_id
    let status = try await ended(id, service: service)
    #expect(status.state == .completed_with_errors)
    #expect(status.failed == 2)
    #expect(status.events.first?.error?.code == "invalid_item")
    #expect(await !service.info().loaded)
    let replay = try await service.submit(request)
    #expect(replay.job_id == id && replay.has_more && replay.next_cursor == 0)
    request.items?[0].seed = 14
    await #expect(throws: Usage.self) { try await service.submit(request) }
    request.items?[0].seed = nil
    let page1 = try await service.status(.init(id, limit: 1))
    let page2 = try await service.status(.init(id, after: page1.next_cursor, limit: 1))
    #expect(page1.has_more && !page2.has_more)
    #expect(page2.next_cursor == 2)
    await #expect(throws: Usage.self) { try await service.status(.init(id, after: 3)) }
    await #expect(throws: Usage.self) { try await service.status(.init(id, wait: -1)) }
    let other = InferenceService(options, connection: "stdio")
    await #expect(throws: JobStore.InUse.self) { try await other.startJobs() }
    await service.shutdown()
    let copy = try InferenceService.offlineStatus(.init(id), output: dir)
    #expect(copy.events.map(\.seq) == [1, 2])
    #expect(try await other.submit(request).job_id == id)
    var retry = Submission()
    retry.retry_of = id
    let second = try await other.submit(retry)
    #expect(second.job_id != id && second.total == 2)
    let retried = try await ended(second.job_id, service: other)
    #expect(retried.events.map(\.line_id) == ["0", "1"])
    await other.shutdown()
}

@Test func repairInterruptedAppendAndResumeOnlyMissing() async throws {
    let dir = try scratch()
    defer { try? FileManager.default.removeItem(at: dir) }
    let options = try Options(["--models", dir.path, "--output", dir.path])
    var bad = Line(text: "テスト")
    bad.adapter = "absent"
    let plan = try JobPlan(Submission(), lines: [bad, bad, bad], options: options)
    let id: String
    do {
        let store = try JobStore(output: dir)
        id = try store.create(plan, requestID: nil, key: nil).status.job_id
        let work = try Journal(id, store: store)
        try work.append(2, state: .failed, error: plan.items[2].error)
        let tail = try FileHandle(forWritingTo: work.dir.appending(path: "results.jsonl"))
        try tail.seekToEnd()
        try tail.write(contentsOf: Data(#"{"seq":2"#.utf8))
        try tail.close()
    }
    let changed = try Options(["--models", dir.path, "--output", dir.path, "--decoder", "fast"])
    let blocked = InferenceService(changed, connection: "stdio")
    #expect(try await blocked.status(.init(id)).state == .blocked)
    await blocked.shutdown()
    let server = InferenceService(options, connection: "stdio")
    let result = try await ended(id, service: server)
    #expect(result.events.map(\.seq) == [1, 2, 3])
    #expect(result.events.map(\.index) == [2, 0, 1])
    let manifest = try JobJSON.read(JobStatus.self, URL(fileURLWithPath: try #require(result.manifest)))
    #expect(manifest.events.map(\.index) == [0, 1, 2])
    #expect(!manifest.has_more && manifest.next_cursor == 3)
    await server.shutdown()
}

@Test func optionalAnalysis() {
    let samples = [Float](repeating: 0, count: 200) + [Float](repeating: 0.4, count: 500)
        + [Float](repeating: 0, count: 300)
    let analysis = ClipAnalysis(samples: samples, sampleRate: 1000, text: "[tag]テスト。")
    #expect(analysis.characters_per_second == 3)
    #expect(analysis.quiet_ranges.map(\.start_frame) == [0, 700])
    #expect(analysis.quiet_ranges.map(\.end_frame) == [200, 1000])
}

@Test func localResumeDoesNotRunOtherPlans() async throws {
    let dir = try scratch()
    defer { try? FileManager.default.removeItem(at: dir) }
    let options = try Options(["--output", dir.path])
    var invalid = Line(text: "失敗")
    invalid.speaker = "missing"
    let plan = try JobPlan(Submission(), lines: [invalid], options: options)
    let ids: [String]
    do {
        let store = try JobStore(output: dir)
        ids = try (0..<2).map { _ in try store.create(plan, requestID: nil, key: nil).status.job_id }
    }
    let cli = InferenceService(options, connection: "cli")
    let chosen = try await ended(ids[1], service: cli)
    #expect(chosen.failed == 1)
    #expect(try InferenceService.offlineStatus(.init(ids[0]), output: dir).state == .queued)
    let secondary = InferenceService(options, connection: "stdio")
    try await secondary.prepareStdio()
    #expect(await secondary.info().job_store_busy)
    await cli.shutdown()
    try await secondary.startJobs()
    #expect(await !secondary.info().job_store_busy)
    #expect(try await ended(ids[0], service: secondary).failed == 1)
    await secondary.shutdown()
}

@Test func pickOrderAndFrameCounts() throws {
    let dir = try scratch()
    defer { try? FileManager.default.removeItem(at: dir) }
    let store = try JobStore(output: dir)
    let options = try Options(["--output", dir.path])
    let lines = try Plans.decode(Data(#"[{"line_id":"1","text":"a"},{"line_id":"2","text":"b"}]"#.utf8))
    let plan = try JobPlan(Submission(), lines: lines, options: options)
    let id = try store.create(plan, requestID: nil, key: nil).status.job_id
    let journal = try Journal(id, store: store)
    try journal.append(0, state: .ready, name: "0000.wav", frames: 48001)
    try journal.append(1, state: .ready, name: "0001.wav", frames: 72000)
    try journal.finish(.completed, store: store)
    let first = Pick(job_id: id, line_id: "1", take_id: "A")
    let second = Pick(job_id: id, line_id: "2", take_id: "A")
    let chosen = try resolvePicks([second, first], output: dir)
    #expect(chosen.map(\.frames) == [72000, 48001])
    #expect(chosen[0].seconds == 1.5)
    #expect(throws: Usage.self) { try resolvePicks([first, first], output: dir) }
    #expect(throws: Usage.self) { try resolvePicks([Pick(job_id: id, line_id: "2", take_id: "B")], output: dir) }
}

@Test func isolateMissingTextAndClassifyErrors() throws {
    let lines = try Plans.decode(Data(#"[{"text":"一"},{"line_id":"empty"},{"text":"三"}]"#.utf8))
    let plan = try JobPlan(Submission(), lines: lines, options: Options([]))
    #expect(plan.items[0].effective?.text == "一")
    #expect(plan.items[1].error?.code == "invalid_item")
    #expect(plan.items[2].effective?.text == "三")
    #expect(!JobError.inference(IrodoriTTSError.tokenizer("token limit")).retryable)
    #expect(!JobError.inference(IrodoriTTSError.weights("bad shape")).retryable)
    #expect(JobError.inference(CocoaError(.fileReadNoSuchFile)).code == "missing_asset")
    #expect(JobError.inference(CocoaError(.fileReadNoSuchFile)).retryable)
}
