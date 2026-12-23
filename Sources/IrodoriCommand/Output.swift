import Foundation
import IrodoriKit

package struct AudioFile: Codable, Sendable {
    package let id: String?
    package let index: Int
    package let path: String
    package let seconds: Double
    package let sampleRate: Int
    package let metrics: InferenceMetrics
}

package struct BatchResult: Codable, Sendable {
    package let files: [AudioFile]
    package let elapsed: Double
    package let rtf: Double
    package let mode: BatchMode
}

private actor Writer {
    let folder: URL
    var files = [AudioFile]()

    init(_ root: URL) throws {
        folder = root.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o700])
    }

    func write(_ index: Int, _ speech: Speech) throws {
        let dest = folder.appending(path: String(format: "%04d.wav", index))
        try speech.wav().write(to: dest, options: .withoutOverwriting)
        files.append(.init(id: speech.id, index: index, path: dest.path, seconds: speech.duration,
                           sampleRate: speech.sampleRate, metrics: speech.metrics))
    }
}

package func render(_ requests: [SpeechRequest], engine: IrodoriEngine, output: URL, mode: BatchMode) async throws -> BatchResult {
    guard !requests.isEmpty else { throw Usage("Expected at least one line") }
    let writer = try Writer(output)
    let start = ProcessInfo.processInfo.systemUptime
    do {
        try await engine.batch(requests, mode: mode) { try await writer.write($0, $1) }
        let elapsed = ProcessInfo.processInfo.systemUptime - start
        let files = await writer.files
        let seconds = files.reduce(0) { $0 + $1.seconds }
        return BatchResult(files: files, elapsed: elapsed, rtf: elapsed / seconds, mode: mode)
    } catch {
        // Only remove the fresh per-request folder. Caller-provided paths never enter a filename.
        try? FileManager.default.removeItem(at: writer.folder)
        throw error
    }
}
