import Darwin
import Foundation
import IrodoriKit

package struct Speaker: Codable, Sendable {
    let version: String?
    let adapter, reference, voice, style: String?
    let seconds: Float?
    let seed: Int?
}

/// Shared by short calls, JSON arrays, JSON Lines and durable jobs.
package struct Line: Codable, Sendable {
    // Decode absent text as a per-item problem so neighbouring takes survive.
    package var text: String?
    package var id, line_id, take_id, speaker, reading: String?
    package var voice, style, adapter, reference: String?
    package var seed: Int?
    package var seconds: Float?

    package init(text: String) { self.text = text }

    func resolve(in options: Options) throws -> SpeechRequest {
        let defaults = try speaker.map { key in
            guard let value = options.speakers[key] else { throw Usage("Unknown speaker alias") }
            return value
        }
        guard let text, !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              text.utf8.count <= 16384 else { throw Usage("Expected nonblank text up to 16384 bytes") }
        let description = voice ?? (reference == nil ? defaults?.voice : nil)
        let recording = reference ?? (voice == nil ? defaults?.reference : nil)
        return SpeechRequest(text: reading ?? text, id: id, voice: description,
                             style: style ?? defaults?.style, adapter: adapter ?? defaults?.adapter,
                             reference: recording, seed: seed ?? defaults?.seed ?? 0,
                             seconds: seconds ?? defaults?.seconds)
    }
}

package struct ShortBatch: Codable, Sendable {
    package let items: [Line]
    package let mode: BatchMode?
    package init(items: [Line], mode: BatchMode?) {
        self.items = items
        self.mode = mode
    }
}

package enum JobOrder: String, Codable, Sendable {
    case input, adapter
}

package struct Submission: Codable, Sendable {
    package var items: [Line]?
    package var plan, request_id, parent_job_id, retry_of: String?
    package var mode: BatchMode?
    package var order: JobOrder?
    package var analyze: Bool?
    package init() {}
}

package enum Plans {
    package static let maxItems = 4096
    package static let maxBytes = 8 * 1024 * 1024

    package static func decode(_ data: Data) throws -> [Line] {
        guard data.count <= maxBytes else { throw Usage("Plan exceeds 8 MiB") }
        let decoder = JSONDecoder()
        if data.first(where: { ![9, 10, 13, 32].contains($0) }) == 91 {
            return try decoder.decode([Line].self, from: data)
        }
        return try data.split(separator: 10, omittingEmptySubsequences: false).enumerated().compactMap { index, row in
            if row.allSatisfy({ [9, 13, 32].contains($0) }) { return nil }
            do { return try decoder.decode(Line.self, from: row) }
            catch { throw Usage("Invalid JSONL item at line \(index + 1)") }
        }
    }

    /// Resolve relative to an already opened directory. Reject symlinks in every
    /// component, including a link swapped in between inspection and open.
    static func read(_ name: String, in root: URL?) throws -> [Line] {
        guard let root else { throw Usage("Named plans require --plans DIR") }
        guard !name.hasPrefix("/"), !name.utf8.contains(0),
              !name.split(separator: "/").contains(".."),
              name.hasSuffix(".json") || name.hasSuffix(".jsonl") else {
            throw Usage("Expected a relative .json or .jsonl plan under --plans")
        }
        let dir = open(root.path, O_RDONLY | O_DIRECTORY | O_CLOEXEC)
        guard dir >= 0 else { throw Usage("Cannot open the configured plans directory") }
        defer { close(dir) }
        let fd = openat(dir, name, O_RDONLY | O_NOFOLLOW_ANY | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else { throw Usage("Cannot open that plan under --plans, symlinks are disabled") }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        defer { try? handle.close() }
        var detail = stat()
        guard fstat(fd, &detail) == 0, detail.st_mode & S_IFMT == S_IFREG,
              detail.st_size <= maxBytes else { throw Usage("Expected a regular plan file of at most 8 MiB") }
        return try decode(handle.read(upToCount: maxBytes + 1) ?? Data())
    }
}
