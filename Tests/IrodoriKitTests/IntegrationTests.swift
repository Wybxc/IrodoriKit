import Foundation
import Testing
@testable import IrodoriKit

@Test(.enabled(if: ProcessInfo.processInfo.environment["IRODORI_MODELS"] != nil))
func localInference() async throws {
    let env = ProcessInfo.processInfo.environment
    let root = URL(fileURLWithPath: try #require(env["IRODORI_MODELS"]))
    let precision = env["IRODORI_PRECISION"] ?? "fp16"
    let decoder = AudioDecoder(rawValue: env["IRODORI_DECODER"] ?? "standard") ?? .standard
    let options = EngineOptions(model: root.appending(path: precision), codec: root.appending(path: decoder.rawValue),
                                decoder: decoder)
    let engine = try await IrodoriEngine(options)
    #expect(engine.precision == precision)
    let audio = try await engine.synthesize(.init(text: "こんにちは。", seed: 7, seconds: 1.5))
    #expect(audio.samples.count == audio.sampleRate * 3 / 2)
    #expect(audio.samples.contains { abs($0) > 0.001 })
    #expect(audio.wav().count == 44 + 2 * audio.samples.count)
    let decimal = try await engine.synthesize(.init(text: "テスト。", seed: 7, seconds: 2.1))
    #expect(decimal.samples.count == decimal.sampleRate * 21 / 10)

    let item = SpeechRequest(text: "こんにちは。", seed: 7, seconds: 1.5)
    let batch = Collector()
    let mode = try await engine.batch([item, item]) { i, clip in await batch.record(i, clip) }
    let clips = await batch.clips
    try #require(clips.count == 2)
    if decoder == .standard {
        #expect(mode == .pipeline)
        #expect(clips[1].metrics.adapter.start < clips[0].metrics.decode.end)
        #expect(clips[0].metrics.decode.start < clips[1].metrics.sample.end)
    } else {
        #expect(mode == .serial)
        #expect(clips[0].metrics.decode.end <= clips[1].metrics.prepare.start)
    }
    let single = try await engine.batch([item]) { _, _ in }
    #expect(single == .serial)
}

private actor Collector {
    var clips: [Speech] = []
    func record(_ i: Int, _ clip: Speech) {
        #expect(clips.count == i)
        clips.append(clip)
    }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["IRODORI_LORA"] != nil))
func adapterRoundTripAndOverlap() async throws {
    let env = ProcessInfo.processInfo.environment
    let root = URL(fileURLWithPath: try #require(env["IRODORI_MODELS"]))
    let path = URL(fileURLWithPath: try #require(env["IRODORI_LORA"]))
    let precision = env["IRODORI_PRECISION"] ?? "fp16"
    let decoder = AudioDecoder(rawValue: env["IRODORI_DECODER"] ?? "standard") ?? .standard
    let engine = try await IrodoriEngine(.init(model: root.appending(path: precision), codec: root.appending(path: decoder.rawValue),
                                             decoder: decoder, adapters: ["A": path]))
    let plain = SpeechRequest(text: "明日また会いましょう。", seed: 101, seconds: 2.8)
    var adapted = plain
    adapted.adapter = "A"
    let requests = [plain, adapted, plain]
    let serial = Collector()
    let pipeline = Collector()
    try await engine.batch(requests, mode: .serial) { i, s in await serial.record(i, s) }
    try await engine.batch(requests, mode: .pipeline) { i, s in await pipeline.record(i, s) }
    let a = await serial.clips
    let b = await pipeline.clips
    try #require(a.count == 3 && b.count == 3)
    func delta(_ x: Speech, _ y: Speech) -> Float {
        zip(x.samples, y.samples).reduce(Float.zero) { max($0, abs($1.0 - $1.1)) }
    }
    #expect(delta(a[0], a[1]) > 0.01)
    #expect(delta(a[0], a[2]) < 0.0001)
    for (x, y) in zip(a, b) {
        #expect(x.samples.count == y.samples.count)
        #expect(delta(x, y) < 0.0001)
    }
    #expect(b[0].metrics.decode.start < b[1].metrics.sample.end)
    #expect(b[1].metrics.adapter.start < b[0].metrics.decode.end)
}
