import CryptoKit
import Foundation
import Testing
@testable import IrodoriJobs
@testable import IrodoriKit

private actor FakeSpeechEngine: SpeechEngine {
    nonisolated let precision = "fp16"
    private(set) var requests = [SpeechRequest]()
    var rendered: [String] { requests.map(\.text) }
    private var failedOnce = false

    func renderValidated(_ requests: [SpeechRequest], mode: BatchMode,
                         emit: @Sendable (Int, Result<Speech, Error>) async throws -> Void) async throws {
        for (i, request) in requests.enumerated() {
            try Task.checkCancellation()
            self.requests.append(request)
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
    let cleared = try Line(text: "朝", speaker: "host", clearVoice: true).resolve(in: config)
    #expect(cleared.voice == nil && cleared.adapter == "a" && cleared.seed == 9)
    #expect(throws: JobIssue.self) { try Line(text: "朝", voice: "声", reference: "mic").resolve(in: config) }
    #expect(throws: JobIssue.self) { try Line(text: "朝", embedding: "si", clearVoice: true).resolve(in: config) }
    let direct = try Line(text: "朝", speaker: "host", embedding: "si").resolve(in: config)
    #expect(direct.recordings.isEmpty && direct.embedding == "si" && direct.style == "自然に")
    let clips = try Line(text: "朝", speaker: "host", references: ["b", "a"]).resolve(in: config)
    #expect(clips.voice == .recordings(["b", "a"]))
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
    #expect(first.effective?.voice == .recordings(["mic"]) && first.effective?.seed == 9)
    #expect(plan.items[2].effective?.voice == .description("明るい"))
    #expect(plan.pending(excluding: []) == [0, 2, 1])
    #expect(throws: JobIssue.self) { try JobPlan(Submission(), lines: [items[0], items[0]], options: config) }
    #expect(throws: JobIssue.self) { try Plans.decode(Data(#"[{"text":"一","model_id":"other"}]"#.utf8)) }
    try FileManager.default.createSymbolicLink(at: dir.appending(path: "link.jsonl"), withDestinationURL: file)
    for name in ["link.jsonl", "../a.jsonl", file.path, "a.jsonl\0.json"] {
        #expect(throws: JobIssue.self) { try Plans.read(name, in: dir) }
    }
}

/// A header and local assets sufficient for inspection, with no tensor data.
private func checkpoint(in dir: URL, meanFlow: Bool = false) throws -> URL {
    let folder = dir.appending(path: "preview")
    let files = ["preview/tokenizer/tokenizer.json", "preview/tokenizer/tokenizer_config.json"] +
        CodecAssets.standard.graphs.flatMap { graph in
            ["coremldata.bin", "model.mil", "weights/weight.bin"].map { "\(graph).mlmodelc/\($0)" }
        }
    for name in files {
        let file = dir.appending(path: name)
        try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: file)
    }
    let header = meanFlow ? Data(#"""
        {"__metadata__":{"config_json":"{\"prefix_dim\":768,\"flow_parameterization\":\"meanflow\"}","text_encoder_config_json":"{}"},
         "in_proj.weight":{"dtype":"F16","shape":[1280,32]},"out_proj.weight":{"shape":[32,1280]},
         "out_proj.bias":{"shape":[32]},"delta_cond_module.0.weight":{"shape":[1280,512]},
         "delta_cond_module.2.weight":{"shape":[1280,1280]},"delta_cond_module.4.weight":{"shape":[3840,1280]}}
        """#.utf8) : Data(#"""
        {"__metadata__":{"config_json":"{\"prefix_dim\":768}","text_encoder_config_json":"{}"},
         "in_proj.weight":{"dtype":"F16","shape":[1280,32]},"out_proj.weight":{"shape":[32,1280]}}
        """#.utf8)
    var bytes = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) }
    bytes.append(header)
    let file = folder.appending(path: "model.safetensors")
    try bytes.write(to: file, options: .atomic)
    return file
}

@Test func captionFollowsSpeakerWithoutReplacingReference() throws {
    let dir = try scratch()
    defer { try? FileManager.default.removeItem(at: dir) }
    let options = try ServiceConfiguration(engine: .init(model: dir, codec: dir), output: dir,
                                           speakers: ["a": Speaker(reference: "mic", caption: "穏やかに")])
    let line = Line(text: "朝", speaker: "a")
    #expect(try line.resolve(in: options).caption == "穏やかに")
    let data = Data(#"{"text":"朝","speaker":"a","caption":"明るく"}"#.utf8)
    let result = try JSONDecoder().decode(Line.self, from: data).resolve(in: options)
    #expect(result.caption == "明るく" && result.voice == .recordings(["mic"]))
}

@Test func meanFlowRejectsVoiceBeforeLoading() async throws {
    let dir = try scratch()
    defer { try? FileManager.default.removeItem(at: dir) }
    let file = try checkpoint(in: dir, meanFlow: true)
    let options = try ServiceConfiguration(engine: .init(model: file, codec: dir), output: dir,
                                           speakers: ["host": Speaker(voice: "低い声")])
    let engine = FakeSpeechEngine()
    let service = InferenceService(options) { _ in engine }
    let invalid = Line(text: "一", speaker: "host")
    await #expect(throws: IrodoriTTSError.self) { try await service.run([invalid]) }
    let job = try await service.submit(.init(items: [invalid, Line(text: "二", voice: "高い声")]))
    let done = try await finished(job.jobID, on: service)
    #expect(done.failed == 2 && done.events.allSatisfy {
        $0.error?.code == "invalid_item" && $0.error?.retryable == false
    })
    #expect(await service.info().service.loadedModelID == nil)
    await #expect(throws: JobIssue.self) { try await service.submit(.init(retryOf: job.jobID)) }
    let mixed = try await service.submit(.init(items: [invalid, .init(text: "retry"), .init(text: "三", style: "静かに")]))
    let first = try await finished(mixed.jobID, on: service)
    #expect(first.failed == 2 && first.ready == 1)
    let retry = try await service.submit(.init(retryOf: mixed.jobID))
    let second = try await finished(retry.jobID, on: service)
    #expect(second.total == 1 && second.ready == 1)
    #expect(await engine.rendered == ["retry", "三", "retry"])
    await service.shutdown()
}

@Test func discoveryFollowsAnExportUntilWorkIsAccepted() async throws {
    let dir = try scratch()
    defer { try? FileManager.default.removeItem(at: dir) }
    let file = try checkpoint(in: dir)
    let models = try ServiceModels(base: configuration(dir), named: [:], directory: dir)
    let service = InferenceService(models: models) { _ in FakeSpeechEngine() }
    let request = Submission(items: [.init(text: "一")], requestID: "first", modelID: "preview")
    try Data("partial".utf8).write(to: file)
    #expect(await service.info().models.first?.issue != nil)
    await #expect(throws: JobIssue.self) { try await service.submit(request) }
    _ = try checkpoint(in: dir)
    #expect(try await service.info(modelID: "preview").assets.profile?.family == .v5)
    try FileManager.default.removeItem(at: file)
    #expect(await service.info().models.isEmpty)
    _ = try checkpoint(in: dir)
    #expect(await service.info().models.first?.profile?.family == .v5)
    _ = try checkpoint(in: dir)
    let job = try await service.submit(request)
    #expect(try await finished(job.jobID, on: service).ready == 1)
    _ = try checkpoint(in: dir)
    await #expect(throws: JobIssue.self) { try await service.info(modelID: "preview") }
    await service.shutdown()
}

@Test(.timeLimit(.minutes(1)))
func replacementBeforeDispatchOrDuringLoadBlocksOnlyAffectedJobs() async throws {
    let dir = try scratch()
    defer { try? FileManager.default.removeItem(at: dir) }
    let file = try checkpoint(in: dir)
    let valid = FakeSpeechEngine(), replaced = FakeSpeechEngine()
    let service = InferenceService(try configuration(dir)) { options in
        if options.model == dir { return valid }
        _ = try checkpoint(in: dir) // Change the file between the two load checks.
        return replaced
    }
    let active = try await service.submit(.init(items: [.init(text: "一"), .init(text: "hold")]))
    #expect(try await service.status(.init(active.jobID, wait: 5000)).ready == 1)
    let first = try await service.registerModel(at: file)
    let queued = try await service.submit(.init(items: [.init(text: "二")], modelID: first.modelID))
    _ = try checkpoint(in: dir)
    let second = try await service.registerModel(at: file, revision: "next")
    let loading = try await service.submit(.init(items: [.init(text: "三")], modelID: second.modelID))
    let last = try await service.submit(.init(items: [.init(text: "四")]))
    _ = try await service.cancel(active.jobID)
    #expect(try await finished(last.jobID, on: service).ready == 1)
    for job in [queued, loading] {
        let result = try await service.status(.init(job.jobID))
        #expect(result.state == .blocked && result.events.isEmpty)
    }
    #expect(await replaced.rendered.isEmpty)
    #expect(await valid.rendered.last == "四")
    await service.shutdown()
}

@Test(.timeLimit(.minutes(1)))
func queuedModelsStayBoundAcrossSwitchesAndRetries() async throws {
    let dir = try scratch()
    defer { try? FileManager.default.removeItem(at: dir) }
    let studio = FakeSpeechEngine(), preview = FakeSpeechEngine()
    let named = ["studio": dir.appending(path: "a")]
    let models = try ServiceModels(base: configuration(dir), named: named, defaultID: "studio")
    let service = InferenceService(models: models) { $0.model == named["studio"] ? studio : preview }
    let first = try await service.submit(.init(items: [.init(text: "一"), .init(text: "hold")]))
    #expect(try await service.status(.init(first.jobID, wait: 5000)).ready == 1)
    let file = try checkpoint(in: dir)
    let info = try await service.registerModel(at: file, revision: "r1", label: "試作")
    let duplicate = try await service.registerModel(at: file.deletingLastPathComponent(), revision: "r1")
    #expect(info.modelID == duplicate.modelID && duplicate.label == "試作" && info.assets.profile?.family == .v5)
    let catalog = await service.info()
    #expect(!info.loaded && catalog.service.loadedModelID == "studio" && catalog.service.busy)
    #expect(catalog.models.map(\.modelID) == [info.modelID, "studio"])
    let items = [Line(text: "retry")]
    let other = try await service.submit(.init(items: items, requestID: "r", modelID: info.modelID))
    #expect(other.modelRevision == "r1")
    let renamed = try await service.registerModel(at: file, revision: "r1", label: "Preview")
    #expect(renamed.modelID == info.modelID && renamed.label == "Preview")
    #expect(try await service.submit(.init(items: items, requestID: "r", modelID: renamed.modelID)).jobID == other.jobID)
    await #expect(throws: JobIssue.self) { try await service.submit(.init(items: items, requestID: "r")) }
    _ = try await service.cancel(first.jobID)
    #expect(try await finished(other.jobID, on: service).failed == 1)
    let next = try await service.submit(.init(items: [.init(text: "二")]))
    #expect(try await finished(next.jobID, on: service).modelID == "studio")
    await #expect(throws: JobIssue.self) {
        try await service.submit(.init(retryOf: other.jobID, modelID: "studio"))
    }
    let retry = try await service.submit(.init(retryOf: other.jobID))
    let completed = try await finished(retry.jobID, on: service)
    #expect(completed.modelID == info.modelID && completed.modelRevision == "r1")
    #expect(await preview.rendered == ["retry", "retry"])
    #expect(await studio.rendered.last == "二")
    await service.shutdown()
}

@Test func checkpointReplacementCannotRebindAnIDOrResumeItsJob() async throws {
    let dir = try scratch()
    defer { try? FileManager.default.removeItem(at: dir) }
    let config = try configuration(dir)
    let file = try checkpoint(in: dir)
    let service = InferenceService(config) { _ in FakeSpeechEngine() }
    let initial = try await service.registerModel(at: file)
    let tokenizer = dir.appending(path: "preview/tokenizer/tokenizer.json")
    try FileManager.default.removeItem(at: tokenizer)
    let report = try await service.info(modelID: initial.modelID)
    #expect(report.assets.missing == ["model/tokenizer/tokenizer.json"])
    await #expect(throws: JobIssue.self) { try await service.registerModel(at: file) }
    try Data("{}".utf8).write(to: tokenizer)
    #expect(try await service.info(modelID: initial.modelID).assets.missing.isEmpty)
    let request = Submission(items: [.init(text: "一"), .init(text: "hold")],
                             requestID: "interrupted", modelID: initial.modelID)
    let job = try await service.submit(request)
    #expect(try await service.status(.init(job.jobID, wait: 5000)).ready == 1)
    _ = try checkpoint(in: dir) // Same size and path, replaced atomically.
    #expect(try await service.submit(request).jobID == job.jobID)
    await #expect(throws: JobIssue.self) { try await service.registerModel(at: file) }
    await #expect(throws: JobIssue.self) { try await service.submit(.init(items: [.init(text: "二")], modelID: initial.modelID)) }
    let replacement = try await service.registerModel(at: file, revision: "r2")
    #expect(replacement.modelID != initial.modelID && !replacement.loaded)
    await service.shutdown()
    let restarted = InferenceService(config) { _ in FakeSpeechEngine() }
    let blocked = try await restarted.submit(request)
    #expect(blocked.jobID == job.jobID && blocked.state == .blocked && blocked.ready == 1)
    await #expect(throws: JobIssue.self) {
        try await restarted.submit(.init(items: [.init(text: "違う")], requestID: "interrupted", modelID: initial.modelID))
    }
    await restarted.shutdown()
}

@Test func replayUsesSubmittedScriptEvenWhenTheServiceChanges() async throws {
    let dir = try scratch()
    defer { try? FileManager.default.removeItem(at: dir) }
    let script = dir.appending(path: "scene.jsonl")
    try Data(#"{"text":"一","speaker":"guest"}"#.utf8).write(to: script)
    let config = try ServiceConfiguration(engine: .init(model: dir, codec: dir), output: dir,
                                          speakers: ["guest": .init(seed: 1)], plans: dir)
    let first = InferenceService(config) { _ in FakeSpeechEngine() }
    let request = Submission(plan: "scene.jsonl", requestID: "scene")
    let job = try await first.submit(request)
    #expect(try await finished(job.jobID, on: first).ready == 1)
    let inline = Submission(items: [.init(text: "一", speaker: "guest")], requestID: "scene")
    #expect(try await first.submit(inline).jobID == job.jobID)
    try Data(#"{"text":"二","speaker":"guest"}"#.utf8).write(to: script)
    await #expect(throws: JobIssue.self) { try await first.submit(request) }
    try FileManager.default.removeItem(at: script)
    #expect(try await first.submit(request).jobID == job.jobID)
    await first.shutdown()

    let empty = try ServiceModels(base: configuration(dir), named: [:])
    let next = InferenceService(models: empty)
    #expect(try await next.submit(inline).jobID == job.jobID)
    #expect(try await next.submit(request).jobID == job.jobID)
    await #expect(throws: JobIssue.self) {
        try await next.submit(.init(plan: "scene.jsonl", requestID: "scene", analyze: true))
    }
    #expect(await next.info().service.loadedModelID == nil)
    await next.shutdown()
}

@Test func legacyPlansRequireOneMatchingTarget() throws {
    let dir = try scratch()
    defer { try? FileManager.default.removeItem(at: dir) }
    let config = try configuration(dir)
    var plan = try JobPlan(Submission(), lines: [.init(text: "一")], options: config)
    plan.configuration.modelID = nil
    let one = ServiceModels(config)
    #expect(try one.restore(plan)?.modelID == config.modelID)
    let two = try ServiceModels(base: config, named: ["a": dir, "b": dir], defaultID: "a")
    plan.configuration = try JobConfiguration(options: two.resolve("a"), lines: [.init(text: "一")])
    plan.configuration.modelID = nil
    #expect(try two.restore(plan) == nil)
    plan.configuration.modelID = "b"
    #expect(try two.restore(plan)?.modelID == "b")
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
    #expect(result.schemaVersion == .v2 && result.events.allSatisfy { $0.schemaVersion == .v2 })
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
    let file = try checkpoint(in: dir)
    let fileURL = dir.appending(path: "host.speaker.safetensors")
    try Data("voice".utf8).write(to: fileURL)
    let config = try ServiceConfiguration(engine: .init(model: file, codec: dir, embeddings: ["host": fileURL]),
                                          output: dir, speakers: ["host": Speaker(embedding: "host", style: "自然に")])
    let first = InferenceService(config) { _ in FakeSpeechEngine() }
    let request = Submission(items: [.init(text: "一", speaker: "host", clearVoice: true),
                                     .init(text: "hold", speaker: "host", split: .auto),
                                     .init(text: "三")], requestID: "resume")
    let job = try await first.submit(request)
    let other = try await first.submit(.init(items: [.init(text: "別")]))
    #expect(try await first.status(.init(job.jobID, wait: 5000)).ready == 1)
    let engine = FakeSpeechEngine()
    let next = InferenceService(config, recovery: .requestedOnly) { _ in engine }
    try await next.recoverIfAvailable()
    #expect(await next.info().service.jobStoreBusy)
    await first.shutdown()

    let tail = try FileHandle(forWritingTo: URL(fileURLWithPath: job.results))
    try tail.seekToEnd()
    try tail.write(contentsOf: Data(#"{"seq":2"#.utf8))
    try tail.close()
    let resumed = try await next.status(.init(job.jobID))
    #expect(resumed.ready == 1)
    #expect(job.sampling?.strategy == .grouped && job.sampling?.limit == 2)
    #expect(resumed.sampling == job.sampling)
    #expect(try JobPlan.read(jobID: job.jobID, output: dir).sampling == resumed.sampling)
    #expect(other.sampling?.strategy == .independent && other.sampling?.limit == 1)
    while await engine.rendered.isEmpty { try Task.checkCancellation(); await Task.yield() }
    let stopped = try await next.cancel(job.jobID)
    #expect(stopped.state == .cancelled && stopped.ready == 1 && stopped.cancelled == 2)
    #expect(await engine.rendered == ["hold"])
    let restored = try #require(await engine.requests.first)
    #expect(restored.voice == .embedding("host") && restored.style == "自然に" && restored.split == .auto)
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

@Test func oldVoicePlansStayUntouchedAndReserveTheirRequestIDs() async throws {
    let dir = try scratch()
    defer { try? FileManager.default.removeItem(at: dir) }
    let config = try configuration(dir)
    let request = Submission(items: [.init(text: "朝")], requestID: "old")
    let id: String
    do {
        let store = try JobStore(output: dir)
        let plan = try JobPlan(request, lines: [.init(text: "朝", reference: "host")], options: config)
        id = try store.create(plan, requestID: "old", submission: nil).status.jobID
    }
    let folder = dir.appending(path: "jobs/\(id)")
    for version in [1, 0] {
        let state = folder.appending(path: "state.json")
        for name in ["state.json", "plan.json"] {
            let url = folder.appending(path: name)
            var record = try #require(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
            record["schema_version"] = version == 1 ? 1 : nil
            if name == "plan.json" {
                var items = try #require(record["items"] as? [[String: Any]])
                items[0]["effective"] = ["text": "朝", "reference": "host", "seed": 0]
                record["items"] = items
            }
            try JSONSerialization.data(withJSONObject: record).write(to: url)
        }
        let before = try Data(contentsOf: state)
        #expect(throws: JobIssue.self) { try JobPlan.read(jobID: id, output: dir) }
        let engine = FakeSpeechEngine()
        let service = InferenceService(config) { _ in engine }
        await #expect(throws: JobIssue.self) { try await service.submit(request) }
        await #expect(throws: JobIssue.self) { try await service.status(.init(id)) }
        let fresh = try await service.submit(.init(items: [.init(text: "新")]))
        #expect(try await finished(fresh.jobID, on: service).ready == 1)
        await service.shutdown()
        #expect(await engine.rendered == ["新"])
        #expect(try Data(contentsOf: state) == before)
    }
}

@Test func versionsAndSamePathVoiceChanges() async throws {
    let dir = try scratch()
    defer { try? FileManager.default.removeItem(at: dir) }
    let recording = dir.appending(path: "mic.wav")
    let second = dir.appending(path: "second.wav")
    let history = dir.appending(path: "before.wav")
    let embedding = dir.appending(path: "host.speaker.safetensors")
    for file in [second, history, embedding] { try Data(file.lastPathComponent.utf8).write(to: file) }
    let adapter = dir.appending(path: "adapter_model.safetensors")
    try Data("first".utf8).write(to: recording)
    try Data("voice".utf8).write(to: adapter)
    let config = try ServiceConfiguration(engine: .init(model: dir, codec: dir, adapters: ["a": dir],
                                                         references: ["mic": recording, "b": second, "prev": history],
                                                         embeddings: ["host": embedding], referenceEncoder: dir),
                                          output: dir)
    let lines = [Line(text: "こんにちは", adapter: "a", references: ["mic", "b"], split: .auto),
                 Line(text: "朝", embedding: "host", continuation: .init(audio: "prev", originalText: "夜。"))]
    let plan = try JobPlan(Submission(), lines: lines, options: config)
    let id: String
    do {
        let store = try JobStore(output: dir)
        id = try store.create(plan, requestID: nil, submission: nil).status.jobID
    }
    let saved = try JobPlan.read(jobID: id, output: dir)
    #expect(saved.schemaVersion == .v2)
    #expect(saved.configuration.revisions?.voiceSHA256.count == 5)
    var different = config.engine
    different.dtype = .fp32
    let changed = try ServiceConfiguration(engine: different, output: dir)
    let bindings = try JobConfiguration(options: changed, lines: lines)
    #expect(!saved.configuration.matches(bindings))
    for file in [recording, second, history, embedding, adapter] {
        let original = try Data(contentsOf: file)
        try Data("other".utf8).write(to: file, options: .atomic)
        let service = InferenceService(config) { _ in FakeSpeechEngine() }
        #expect(try await service.status(.init(id)).state == .blocked)
        #expect(await service.info().service.loadedModelID == nil)
        await service.shutdown()
        try original.write(to: file, options: .atomic)
    }
    let service = InferenceService(config) { _ in FakeSpeechEngine() }
    #expect(try await finished(id, on: service).ready == 2)
    await service.shutdown()
    let encoded = String(decoding: try JobJSON.data(plan), as: UTF8.self)
    for version in [1, 99] {
        let invalid = encoded.replacingOccurrences(of: #""schema_version":2"#, with: "\"schema_version\":\(version)")
        #expect(throws: JobIssue.self) { try JSONDecoder().decode(JobPlan.self, from: Data(invalid.utf8)) }
    }
}

@Test func packagedDecoderIdentitySurvivesRelocationButRejectsChangedGraphs() throws {
    let root = try scratch()
    defer { try? FileManager.default.removeItem(at: root) }
    let first = root.appending(path: "first")
    let second = root.appending(path: "second")
    func hash(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
    var files = [String: String]()
    for graph in CodecAssets.standard.graphs + [CodecAssets.smallStage3] {
        for filename in CodecAssets.required + CodecAssets.optional {
            let key = "standard/\(graph).mlmodelc/\(filename)"
            let url = first.appending(path: key)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            let data = Data(key.utf8)
            try data.write(to: url)
            files[key] = hash(data)
        }
    }
    let records = files.keys.sorted().map { "\(files[$0]!)  \($0)\n" }.joined()
    let manifest: [String: Any] = [
        "schema_version": 1, "id": "irodorikit-dacvae-coreml", "type": "standard",
        "sample_rate": 48000, "precision": "fp16", "stage3_windows": [576, 1536],
        "fingerprint": hash(Data(records.utf8)), "version": "1.0.0", "files": files,
    ]
    try JSONSerialization.data(withJSONObject: manifest).write(to: first.appending(path: "manifest.json"))
    func config(_ folder: URL) throws -> ServiceConfiguration {
        try ServiceConfiguration(engine: EngineOptions(model: root, codec: folder), output: root)
    }
    let artifact = try #require(DecoderAssets(directory: first).artifact)
    #expect(artifact.codecID == .dacvae)
    var wrong = manifest
    wrong["codec_id"] = "another-format"
    try JSONSerialization.data(withJSONObject: wrong).write(to: first.appending(path: "manifest.json"))
    #expect(throws: IrodoriTTSError.self) { try DecoderAssets(directory: first) }
    try JSONSerialization.data(withJSONObject: manifest).write(to: first.appending(path: "manifest.json"))
    let old = try JobConfiguration(options: config(first), lines: [])
    try FileManager.default.moveItem(at: first, to: second)
    let restored = try config(second.appending(path: "standard"))
    let current = try JobConfiguration(options: restored, lines: [])
    #expect(old.matches(current))
    #expect(try DecoderAssets(directory: second).revision == "1.0.0")
    try Data("changed".utf8).write(to: second.appending(path: files.keys.first!), options: .atomic)
    #expect(throws: IrodoriTTSError.self) { try JobConfiguration(options: restored, lines: []) }
}
