import Foundation
import IrodoriKit
import IrodoriJobs

let args = CommandLine.arguments
guard (4...5).contains(args.count), ["speak", "job"].contains(args[1]) else {
    print("Usage: IrodoriExample speak|job MODEL OUTPUT [DECODER]")
    exit(1)
}

let model = URL(fileURLWithPath: args[2])
let output = URL(fileURLWithPath: args[3])
let directory: URL
if args.count == 5 {
    directory = URL(fileURLWithPath: args[4], isDirectory: true)
} else if let bundled = Bundle.main.url(forResource: "Decoder", withExtension: nil) {
    directory = bundled
} else {
    throw CocoaError(.fileNoSuchFile)
}
let decoder = try DecoderAssets(directory: directory)
let options = EngineOptions(model: model, codec: decoder.directory, decoder: decoder.kind)

if args[1] == "speak" {
    let engine = try await IrodoriEngine(options)
    let speech = try await engine.synthesize(.init(text: "こんにちは。", seed: 42))
    try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
    let file = output.appending(path: "greeting.wav")
    try speech.wav().write(to: file, options: .atomic)
    print(file.path)
} else {
    let service = InferenceService(try ServiceConfiguration(
        engine: options, output: output, speakers: ["host": Speaker(voice: "明るい女性の声。")]))
    let job = try await service.submit(Submission(items: [
        Line(text: "おはようございます。", lineID: "1", takeID: "A", speaker: "host", seed: 1),
        Line(text: "おはようございます。", lineID: "1", takeID: "B", speaker: "host", seed: 2),
    ]))
    var page = job
    repeat {
        page = try await service.status(StatusQuery(job.jobID, after: page.nextCursor, wait: 5000))
        for event in page.events {
            if let file = event.file { print(URL(fileURLWithPath: page.directory).appending(path: file).path) }
            if let error = event.error { print(error.message) }
        }
    } while page.hasMore || !page.state.finished
    await service.shutdown()
    guard page.state == .completed else { print(page.state.rawValue); exit(2) }
}
