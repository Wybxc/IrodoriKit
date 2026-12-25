// Developer harness. No trace collection or power sampling runs in the inference library.
import Foundation
import IrodoriCommand
import IrodoriKit
import IrodoriJobs

private let runID = UUID()

struct Trial: Encodable {
    let run: UUID
    let family: ModelFamily
    let generator: GeneratorKind
    let steps: Int
    let pair: Int
    let mode: BatchMode
    let decoder: AudioDecoder
    let gpuDecodeFraction: Double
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

func trial(_ engine: IrodoriEngine, _ items: [SpeechRequest], _ pair: Int, _ mode: BatchMode,
           to output: FileHandle) async throws {
    let metrics = Measurements()
    let epoch = Date().timeIntervalSince1970
    let start = ProcessInfo.processInfo.systemUptime
    let schedule = try await engine.batch(items, mode: mode) { _, clip in await metrics.record(clip) }
    let elapsed = ProcessInfo.processInfo.systemUptime - start
    let result = await Trial(run: runID, family: engine.profile.family, generator: engine.profile.generator,
                             steps: engine.profile.samplingSteps, pair: pair, mode: schedule, decoder: engine.options.decoder,
                             gpuDecodeFraction: engine.options.gpuDecodeFraction,
                             startEpoch: epoch, uptime: start, elapsed: elapsed,
                             audioSeconds: metrics.seconds, stages: metrics.stages)
    var line = try JSONEncoder().encode(result)
    line.append(10)
    try output.write(contentsOf: line)
}

do {
    configureCommandPrecision()
    let options = try Options(Array(CommandLine.arguments.dropFirst()), extra: ["input", "pairs", "sizes", "model-id"])
    let file = options.flags["input"] ?? "Benchmarks/workloads/lines.json"
    let selected = try options.selected
    let requests = try JSONDecoder().decode([Line].self, from: Data(contentsOf: URL(fileURLWithPath: file)))
        .map { try $0.resolve(in: selected) }
    let pairs = Int(options.flags["pairs"] ?? "4") ?? 0
    guard pairs > 0, !requests.isEmpty else { throw Usage("Need positive --pairs and a nonempty batch") }
    let batches: [[SpeechRequest]]
    let warmup: [SpeechRequest]
    if let sizes = options.flags["sizes"] {
        let counts = try sizes.split(separator: ",", omittingEmptySubsequences: false).map { value in
            guard let n = Int(value), (1...32).contains(n) else { throw Usage("Use --sizes 1,2,4,8,16") }
            return n
        }
        guard Set(counts).count == counts.count else { throw Usage("Use distinct batch sizes") }
        batches = counts.map { Array(repeating: requests[0], count: $0) }
        warmup = Array(repeating: requests[0], count: 2)
    } else {
        batches = [requests]
        warmup = requests
    }
    let output = try reserveJSONOutput()
    let engine = try await IrodoriEngine(selected.engine)
    // Warm all sentence shapes and graphs. Pair -1 is excluded from analysis.
    try await trial(engine, warmup, -1, .pipeline, to: output)
    for pair in 0..<pairs {
        // Rotate size order each round. For each size, alternate which mode runs first.
        for offset in batches.indices {
            let index = (pair + offset) % batches.count
            let order: [BatchMode] = (pair + index).isMultiple(of: 2) ? [.serial, .pipeline] : [.pipeline, .serial]
            for mode in order { try await trial(engine, batches[index], pair, mode, to: output) }
        }
    }
} catch {
    FileHandle.standardError.write(Data("irodori-bench: \(error.localizedDescription)\n".utf8))
    exit(1)
}
