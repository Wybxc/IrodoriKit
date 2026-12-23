// Developer harness. No trace collection or power sampling runs in the inference library.
import Foundation
import IrodoriCommand
import IrodoriKit

struct Trial: Encodable {
    let pair: Int
    let mode: BatchMode
    let decoder: AudioDecoder
    let startEpoch, uptime, elapsed, audioSeconds: Double
    let stages: [InferenceMetrics]
}

actor Measurements {
    var seconds: Double = 0
    var stages: [InferenceMetrics] = []
    func record(_ speech: Speech) {
        seconds += speech.duration
        stages.append(speech.metrics)
    }
}

func trial(_ engine: IrodoriEngine, _ items: [SpeechRequest], _ pair: Int, _ mode: BatchMode) async throws {
    let metrics = Measurements()
    let epoch = Date().timeIntervalSince1970
    let start = ProcessInfo.processInfo.systemUptime
    try await engine.batch(items, mode: mode) { _, clip in await metrics.record(clip) }
    let elapsed = ProcessInfo.processInfo.systemUptime - start
    let result = await Trial(pair: pair, mode: mode, decoder: engine.options.decoder,
                             startEpoch: epoch, uptime: start, elapsed: elapsed,
                             audioSeconds: metrics.seconds, stages: metrics.stages)
    var line = try JSONEncoder().encode(result)
    line.append(10)
    try FileHandle.standardOutput.write(contentsOf: line)
}

do {
    let options = try Options(Array(CommandLine.arguments.dropFirst()), extra: ["input", "pairs"])
    let file = options.flags["input"] ?? "Benchmarks/lines.json"
    let requests = try JSONDecoder().decode([SpeechRequest].self, from: Data(contentsOf: URL(fileURLWithPath: file)))
    let pairs = Int(options.flags["pairs"] ?? "4") ?? 0
    guard pairs > 0, !requests.isEmpty else { throw Usage("Need positive --pairs and a nonempty batch") }
    let engine = try await IrodoriEngine(options.engine)
    // Warm all sentence shapes and graphs; pair -1 is excluded from analysis.
    try await trial(engine, requests, -1, .pipeline)
    for pair in 0..<pairs {
        let order: [BatchMode] = pair.isMultiple(of: 2) ? [.serial, .pipeline] : [.pipeline, .serial]
        for mode in order { try await trial(engine, requests, pair, mode) }
    }
} catch {
    FileHandle.standardError.write(Data("irodori-bench: \(error.localizedDescription)\n".utf8))
    exit(1)
}
