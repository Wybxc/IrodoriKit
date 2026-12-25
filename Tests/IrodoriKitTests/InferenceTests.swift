import Foundation
import Testing
@testable import IrodoriKit

@Test func scheduling() {
    #expect(BatchMode.auto.resolved(for: .standard, count: 1) == .serial)
    #expect(BatchMode.auto.resolved(for: .standard, count: 2) == .pipeline)
    #expect(BatchMode.auto.resolved(for: .fast, count: 2) == .serial)
    #expect(BatchMode.pipeline.resolved(for: .fast, count: 2) == .pipeline)
    #expect(BatchMode.serial.resolved(for: .standard, count: 2) == .serial)
}

@Test func compatibleRunsRespectOrderAndPaddingBudget() {
    let a = SpeechRequest(text: "あ", seconds: 4)
    let b = SpeechRequest(text: "い", seconds: 5)
    let other = SpeechRequest(text: "う", adapter: "B", seconds: 5)
    let long = SpeechRequest(text: "え", seconds: 30)
    let predicted = SpeechRequest(text: "お")
    #expect(canPack([500, 500], request: a, context: 128))
    #expect(!canPack([500, 500], request: a, context: 400))
    #expect(!canPack([50, 50], request: a, context: 1100))
    let script = [a, b, other, long, long, predicted, predicted, a]
    #expect(microBatchRanges(script, limit: 4) == [0..<2, 2..<3, 3..<4, 4..<5, 5..<7, 7..<8])
}

private actor Collector {
    var clips = [Speech]()
    func record(_ index: Int, _ speech: Speech) {
        #expect(clips.count == index)
        clips.append(speech)
    }
}

private func difference(_ a: Speech, _ b: Speech) -> Float {
    zip(a.samples, b.samples).reduce(Float.zero) { max($0, abs($1.0 - $1.1)) }
}

private struct Stop: Error {}

@Test func failedGroupIsolatesRowsUnlessCancelled() async throws {
    let rows: [Result<Int, Error>] = [.success(1), .success(2)]
    var attempts = 0
    let outputs = try await sampleWithFallback(rows, grouped: { _ in
        attempts += 1
        throw Stop()
    }, single: { row in
        if row == 1 { throw Stop() }
        return row
    })
    #expect(attempts == 1)
    #expect(throws: Stop.self) { try outputs[0].get() }
    #expect(try outputs[1].get() == 2)
    await #expect(throws: CancellationError.self) {
        try await sampleWithFallback(rows, grouped: { _ in throw CancellationError() },
                                     single: { row in Issue.record("Unexpected replay"); return row })
    }
}

/// One engine per run exercises recovery and adapter restoration on warm state.
@Test(.enabled(if: ProcessInfo.processInfo.environment["IRODORI_MODELS"] != nil))
func localInference() async throws {
    let env = ProcessInfo.processInfo.environment
    let root = URL(fileURLWithPath: try #require(env["IRODORI_MODELS"]))
    let precision = env["IRODORI_PRECISION"] ?? "fp16"
    let decoder = try #require(AudioDecoder(rawValue: env["IRODORI_DECODER"] ?? "standard"))
    let adapters = ["A": env["IRODORI_LORA"], "B": env["IRODORI_LORA_B"]].compactMapValues {
        $0.map { URL(fileURLWithPath: $0) }
    }
    let dtype = env["IRODORI_DTYPE"].flatMap(WeightDType.init(rawValue:))
    let checkpoint = env["IRODORI_CHECKPOINT"].map { URL(fileURLWithPath: $0) } ?? root.appending(path: precision)
    var options = EngineOptions(
        model: checkpoint, codec: root.appending(path: decoder.rawValue),
        decoder: decoder, adapters: adapters, dtype: dtype)
    if let path = env["IRODORI_CODEC"] { options.codec = URL(fileURLWithPath: path) }
    if let value = env["IRODORI_GPU_DECODE"] { options.gpuDecodeFraction = try #require(Double(value)) }
    options.microBatchSize = 2
    let report = options.inspect()
    #expect(report.precision == precision)
    let temporary = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: temporary) }
    let encoder = root.appending(path: "reference")
    if decoder == .standard && report.profile?.generator == .rf && FileManager.default.fileExists(atPath: encoder.path) {
        try FileManager.default.createDirectory(at: temporary, withIntermediateDirectories: true)
        options.referenceEncoder = encoder
        options.references = ["short": temporary.appending(path: "s.wav"), "long": temporary.appending(path: "l.wav")]
    }
    let engine = try await IrodoriEngine(options)
    #expect(engine.precision == (dtype?.rawValue ?? precision))
    #expect(report.profile == engine.profile)
    let plain = SpeechRequest(text: "明日また会いましょう。", id: "base", seed: 101, seconds: 2.1)
    if engine.profile.generator == .meanflow {
        var unsupported = plain
        unsupported.voice = .description("落ち着いた声")
        await #expect(throws: IrodoriTTSError.self) { try await engine.synthesize(unsupported) }
    }
    if engine.profile.capabilities.supportsContinuation {
        let first = try await engine.synthesizeSegment(.init(text: "朝。", seconds: 1.04))
        let next = try await engine.synthesizeSegment(.init(text: "昼。", seconds: 1), following: first.history)
        let wrong = CodecSpec(id: .init(rawValue: "other"), family: .dacvae,
                              latentDimension: 32, sampleRate: 48000, hopLength: 1920)
        let incompatible = SpeechHistory(transcript: "朝。", frames: try CodecFrames(first.history.frames.values, spec: wrong))
        await #expect(throws: IrodoriTTSError.self) {
            try await engine.synthesizeSegment(plain, following: incompatible)
        }
        #expect(next.speech.metrics.historyFrames == 26)
        #expect(next.speech.samples.count == decoder.sampleRate)
    }
    var items = [plain]
    for alias in adapters.keys.sorted() {
        var item = plain
        item.id = alias
        item.adapter = alias
        items.append(item)
    }
    items.append(SpeechRequest(text: "こんにちは。", id: "next", seed: 7, seconds: 1.5))
    items.append(plain)

    await #expect(throws: Stop.self) {
        try await engine.batch([plain, plain], mode: .pipeline) { _, _ in throw Stop() }
    }
    let cancelled = Task {
        withUnsafeCurrentTask { $0?.cancel() }
        return try await engine.synthesize(plain)
    }
    await #expect(throws: CancellationError.self) { try await cancelled.value }

    var pair = [plain, SpeechRequest(text: "駅まで一緒に行きましょうか。", id: "second", seed: 7, seconds: 2.6)]
    for i in pair.indices {
        pair[i].adapter = adapters.keys.sorted().first
        let prompt = i == 0 ? "明るく" : "少しゆっくり話す"
        if engine.profile.family == .v4 { pair[i].caption = prompt }
        else { pair[i].style = prompt }
    }
    func comparePair(_ pair: [SpeechRequest]) async throws -> [Speech] {
        let reference = Collector(), grouped = Collector()
        try await engine.batch(pair, mode: .serial) { i, s in await reference.record(i, s) }
        try await engine.batch(pair, mode: .pipeline) { i, s in await grouped.record(i, s) }
        let single = await reference.clips, combined = await grouped.clips
        try #require(combined.count == 2 && single.count == 2)
        #expect(single.allSatisfy { $0.metrics.sampling?.actualRows == 1 })
        #expect(combined.allSatisfy { $0.metrics.sampling?.actualRows == 2 &&
            $0.metrics.sampling?.forwardCalls == engine.profile.samplingSteps })
        for (x, y) in zip(single, combined) {
            try #require(x.id == y.id && x.samples.count == y.samples.count)
            let dot = zip(x.samples, y.samples).reduce(0.0) { $0 + Double($1.0 * $1.1) }
            let xx = x.samples.reduce(0.0) { $0 + Double($1 * $1) }
            let yy = y.samples.reduce(0.0) { $0 + Double($1 * $1) }
            let similarity = dot / sqrt(xx * yy)
            #expect(similarity > 0.98)
        }
        return combined
    }

    let clips = try await comparePair(pair)
    for clip in clips {
        if decoder == .standard {
            let execution = try #require(clip.metrics.stage3)
            #expect(execution.aneWindows > 0 && execution.aneSeconds > 0)
            #expect(execution.requestedGPUFraction == options.gpuDecodeFraction)
            let hybrid = options.gpuDecodeFraction > 0 && clip.metrics.frames >= 26
            #expect((execution.gpuWindows > 0) == hybrid)
            #expect((execution.assignedGPUFraction > 0) == hybrid)
        } else {
            #expect(clip.metrics.stage3 == nil)
        }
    }
    if let short = options.references["short"], let long = options.references["long"] {
        try clips[0].wav().write(to: short)
        try clips[1].wav().write(to: long)
        pair[0].text = engine.profile.family == .v4 ? "🤭こんにちは。" : "[happy]こんにちは。"
        pair[1].text = engine.profile.family == .v4 ? "👂また明日の朝にここで会いましょう。" : "[sad]また明日の朝にここで会いましょう。"
        if engine.profile.capabilities.supportsContinuation {
            let history = AudioContinuation(audio: "short", originalText: clips[0].normalizedText)
            let next = try await engine.synthesize(.init(text: "次の朝。", continuation: history, seconds: 1.1))
            #expect(next.normalizedText == "次の朝。")
            #expect(next.samples.count == 52800)
        }
        pair[0].voice = .recordings(["short"])
        pair[1].voice = .recordings(["long"])
        for clip in try await comparePair(pair) {
            let execution = try #require(clip.metrics.sampling)
            #expect(execution.actualRows == 2 && execution.peakBranches >= 3)
        }
    }

    if engine.profile.family == .v4 {
        let automatic = try await engine.synthesize(.init(text: "おはようございます。", caption: "穏やかな声", seed: 19))
        #expect(automatic.metrics.frames > 12)
        #expect(automatic.samples.contains { abs($0) > 0.001 })
    }
    let serial = Collector()
    let pipeline = Collector()
    try await engine.batch(items, mode: .serial) { i, s in await serial.record(i, s) }
    // Reverse the cast so both adapters are heard after a clean base and after each other.
    try await engine.batch(items.reversed(), mode: .pipeline) { i, s in await pipeline.record(i, s) }
    let a = await serial.clips
    let b = await pipeline.clips.reversed()
    try #require(a.map(\.id) == items.map(\.id) && b.map(\.id) == items.map(\.id))
    #expect(a[0].samples.count == decoder.sampleRate * 21 / 10)
    #expect(a[0].samples.contains { abs($0) > 0.001 })
    #expect(a[0].wav().count == 44 + 2 * a[0].samples.count)
    #expect(difference(a[0], a[a.count - 1]) < 0.0001)
    for clip in a.dropFirst().prefix(adapters.count) {
        #expect(difference(a[0], clip) > 0.01)
    }
    for (x, y) in zip(a, b) {
        #expect(x.samples.count == y.samples.count)
        #expect(difference(x, y) < 0.0001)
    }
}

@Test func stage3SplitPreservesContextAndRoundsToWholeGPUTiles() {
    #expect(StandardDecoder.split(width: 12_000, aneWidth: 576, fraction: 0) == nil)
    #expect(StandardDecoder.split(width: 3_000, aneWidth: 576, fraction: 0.4) == nil)
    for width in [3_120, 12_000, 15_000] {
        for window in [576, 1536] {
            for fraction in [0.01, 0.17, 0.4, 1] {
                let cut = StandardDecoder.split(width: width, aneWidth: window, fraction: fraction) ?? 0
                #expect(cut >= window)
                #expect(width - cut >= 1526)
                #expect((width - cut - 10).isMultiple(of: 1516))
            }
        }
    }
    #expect(StandardDecoder.split(width: 12_000, aneWidth: 576, fraction: 0.4) == 12_000 - 3 * 1516 - 10)
}

/// Use the local Small export with a shorter prediction window to exercise real overflow cheaply.
@Test(.enabled(if: ProcessInfo.processInfo.environment["IRODORI_SPLIT_MODEL"] != nil))
func splitTakePreservesVoiceAndOrder() async throws {
    let env = ProcessInfo.processInfo.environment
    let model = URL(fileURLWithPath: try #require(env["IRODORI_SPLIT_MODEL"]))
    let codec = URL(fileURLWithPath: try #require(env["IRODORI_CODEC"]))
    let dir = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    let fm = FileManager.default
    try fm.createDirectory(at: dir, withIntermediateDirectories: true)
    defer { try? fm.removeItem(at: dir) }
    for name in ["model.safetensors", "tokenizer"] {
        try fm.createSymbolicLink(at: dir.appending(path: name), withDestinationURL: model.appending(path: name))
    }
    let data = try Data(contentsOf: model.appending(path: "config.json"))
    var config = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
    var sampler = try #require(config["sampler"] as? [String: Any])
    sampler["max_seconds"] = 1.8
    config["sampler"] = sampler
    try JSONSerialization.data(withJSONObject: config).write(to: dir.appending(path: "config.json"))
    let engine = try await IrodoriEngine(.init(model: dir, codec: codec))
    let lines = [SpeechRequest(text: "明日は晴れ。今日は雨。昨日は曇り。", id: "story"),
                 SpeechRequest(text: "朝。", id: "next", seconds: 1)]
    let baseline = try await engine.synthesize(lines[0])
    let results = Collector()
    try await engine.batch(lines, mode: .pipeline) { i, clip in await results.record(i, clip) }
    let clips = await results.clips
    try #require(clips.map(\.id) == lines.map(\.id))
    let chunks = try #require(clips[0].metrics.chunks)
    try #require(chunks.count == 3)
    #expect(chunks.first?.referenceFrames == nil)
    #expect(chunks.dropFirst().allSatisfy { $0.referenceFrames == chunks[0].frames })
    #expect(clips[1].metrics.referenceFrames == nil)
    #expect(baseline.samples.count == clips[0].samples.count)
    #expect(difference(baseline, clips[0]) < 0.0001)
}
