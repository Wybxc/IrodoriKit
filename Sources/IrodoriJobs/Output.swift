import Foundation
import IrodoriKit

public struct AudioFile: Codable, Sendable {
    public let id: String?
    public let lineID: String?
    public let takeID: String?
    public let speaker: String?
    public let index: Int
    public package(set) var path: String
    public let frames: Int
    public let seconds: Double
    public let sampleRate: Int
    public let metrics: InferenceMetrics

    private enum CodingKeys: String, CodingKey {
        case id, speaker, index, path, frames, seconds, sampleRate, metrics
        case lineID = "line_id"
        case takeID = "take_id"
    }
}

public struct BatchResult: Codable, Sendable {
    public internal(set) var modelID, modelRevision: String?
    public package(set) var files: [AudioFile]
    public let elapsed: Double
    public let rtf: Double
    public let mode: BatchMode

    private enum CodingKeys: String, CodingKey {
        case modelID = "model_id"
        case modelRevision = "model_revision"
        case files, elapsed, rtf, mode
    }
}

private actor Writer {
    let folder: URL
    var files = [AudioFile]()

    init(_ root: URL) throws {
        folder = root.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o700])
    }

    func write(_ index: Int, _ speech: Speech, line: Line) throws {
        let dest = folder.appending(path: String(format: "%04d.wav", index))
        try speech.wav().write(to: dest, options: .atomic)
        files.append(.init(id: speech.id, lineID: line.lineID, takeID: line.takeID,
                           speaker: line.speaker, index: index, path: dest.path,
                           frames: speech.samples.count, seconds: speech.duration,
                           sampleRate: speech.sampleRate, metrics: speech.metrics))
    }
}

public typealias ProgressSink = @Sendable (_ completed: Int, _ total: Int) async -> Void

func render(_ lines: [Line], requests: [SpeechRequest], output: URL, engine: any SpeechEngine,
            schedule: BatchMode, progress: ProgressSink?) async throws -> BatchResult {
    let writer = try Writer(output)
    let start = ProcessInfo.processInfo.systemUptime
    do {
        try await engine.renderValidated(requests, mode: schedule) { index, result in
            try await writer.write(index, result.get(), line: lines[index])
            await progress?(index + 1, lines.count)
        }
        let elapsed = ProcessInfo.processInfo.systemUptime - start
        let files = await writer.files
        let seconds = files.reduce(0) { $0 + $1.seconds }
        return BatchResult(files: files, elapsed: elapsed, rtf: elapsed / seconds, mode: schedule)
    } catch {
        // Only remove the fresh per-request folder. Caller-provided paths never enter a filename.
        try? FileManager.default.removeItem(at: writer.folder)
        throw error
    }
}
