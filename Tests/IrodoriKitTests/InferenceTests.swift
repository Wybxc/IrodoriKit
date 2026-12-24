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
    options.microBatchSize = 2
    let report = options.inspect()
    #expect(report.precision == precision)
    let engine = try await IrodoriEngine(options)
    #expect(engine.precision == (dtype?.rawValue ?? precision))
    #expect(report.generator == engine.generator && report.samplingSteps == engine.samplingSteps)
    let plain = SpeechRequest(text: "明日また会いましょう。", id: "base", seed: 101, seconds: 2.1)
    if engine.generator == .meanflow {
        var unsupported = plain
        unsupported.voice = "落ち着いた声"
        await #expect(throws: IrodoriTTSError.self) { try await engine.synthesize(unsupported) }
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

    var pair = [plain, SpeechRequest(text: "駅まで一緒に行きましょうか。", id: "second", seed: 7, seconds: 2.5)]
    for i in pair.indices {
        pair[i].adapter = adapters.keys.sorted().first
        pair[i].style = i == 0 ? "明るく" : "少しゆっくり話す"
    }
    let reference = Collector(), grouped = Collector()
    try await engine.batch(pair, mode: .serial) { i, s in await reference.record(i, s) }
    try await engine.batch(pair, mode: .pipeline) { i, s in await grouped.record(i, s) }
    let single = await reference.clips, combined = await grouped.clips
    try #require(combined.count == 2 && single.count == 2)
    #expect(combined[0].metrics.sample.start == combined[1].metrics.sample.start)
    for (x, y) in zip(single, combined) {
        try #require(x.id == y.id && x.samples.count == y.samples.count)
        let dot = zip(x.samples, y.samples).reduce(0.0) { $0 + Double($1.0 * $1.1) }
        let xx = x.samples.reduce(0.0) { $0 + Double($1 * $1) }
        let yy = y.samples.reduce(0.0) { $0 + Double($1 * $1) }
        let similarity = dot / sqrt(xx * yy)
        #expect(similarity > 0.98)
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
