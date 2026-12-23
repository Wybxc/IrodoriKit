import Darwin
import Foundation
import IrodoriKit

public struct Speaker: Codable, Sendable {
    public let version: String?
    public let adapter, reference, voice, style: String?
    public let seconds: Float?
    public let seed: Int?

    public init(version: String? = nil, adapter: String? = nil, reference: String? = nil,
                voice: String? = nil, style: String? = nil, seconds: Float? = nil, seed: Int? = nil) {
        self.version = version
        self.adapter = adapter
        self.reference = reference
        self.voice = voice
        self.style = style
        self.seconds = seconds
        self.seed = seed
    }
}

/// Shared by short calls, JSON arrays, JSON Lines and durable jobs.
public struct Line: Codable, Sendable {
    // Decode absent text as a per-item problem so neighbouring takes survive.
    public var text: String?
    public var id, lineID, takeID, speaker, reading: String?
    public var voice, style, adapter, reference: String?
    public var seed: Int?
    public var seconds: Float?

    public init(text: String, id: String? = nil, lineID: String? = nil, takeID: String? = nil,
                speaker: String? = nil, reading: String? = nil, voice: String? = nil, style: String? = nil,
                adapter: String? = nil, reference: String? = nil, seed: Int? = nil, seconds: Float? = nil) {
        self.text = text
        self.id = id
        self.lineID = lineID
        self.takeID = takeID
        self.speaker = speaker
        self.reading = reading
        self.voice = voice
        self.style = style
        self.adapter = adapter
        self.reference = reference
        self.seed = seed
        self.seconds = seconds
    }

    public func resolve(in options: ServiceConfiguration) throws -> SpeechRequest {
        let defaults = try speaker.map { key in
            guard let value = options.speakers[key] else { throw JobIssue("Unknown speaker alias") }
            return value
        }
        guard let text, !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              text.utf8.count <= 16384 else { throw JobIssue("Expected nonblank text up to 16384 bytes") }
        let description = voice ?? (reference == nil ? defaults?.voice : nil)
        let recording = reference ?? (voice == nil ? defaults?.reference : nil)
        return SpeechRequest(text: reading ?? text, id: id, voice: description,
                             style: style ?? defaults?.style, adapter: adapter ?? defaults?.adapter,
                             reference: recording, seed: seed ?? defaults?.seed ?? 0,
                             seconds: seconds ?? defaults?.seconds)
    }

    private enum CodingKeys: String, CodingKey {
        case text, id, speaker, reading, voice, style, adapter, reference, seed, seconds
        case lineID = "line_id"
        case takeID = "take_id"
    }
}

public enum JobOrder: String, Codable, Sendable {
    case input, adapter
}

public struct Submission: Codable, Sendable {
    public var items: [Line]?
    public var plan, requestID, parentJobID, retryOf: String?
    public var mode: BatchMode?
    public var order: JobOrder?
    public var analyze: Bool?

    public init(items: [Line]? = nil, plan: String? = nil, requestID: String? = nil,
                parentJobID: String? = nil, retryOf: String? = nil, mode: BatchMode? = nil,
                order: JobOrder? = nil, analyze: Bool? = nil) {
        self.items = items
        self.plan = plan
        self.requestID = requestID
        self.parentJobID = parentJobID
        self.retryOf = retryOf
        self.mode = mode
        self.order = order
        self.analyze = analyze
    }

    private enum CodingKeys: String, CodingKey {
        case items, plan, mode, order, analyze
        case requestID = "request_id"
        case parentJobID = "parent_job_id"
        case retryOf = "retry_of"
    }
}

public enum Plans {
    public static let maxItems = 4096
    public static let maxBytes = 8 * 1024 * 1024

    public static func decode(_ data: Data) throws -> [Line] {
        guard data.count <= maxBytes else { throw JobIssue("Plan exceeds 8 MiB") }
        let decoder = JSONDecoder()
        if data.first(where: { ![9, 10, 13, 32].contains($0) }) == 91 {
            return try decoder.decode([Line].self, from: data)
        }
        return try data.split(separator: 10, omittingEmptySubsequences: false).enumerated().compactMap { index, row in
            if row.allSatisfy({ [9, 13, 32].contains($0) }) { return nil }
            do { return try decoder.decode(Line.self, from: row) }
            catch { throw JobIssue("Invalid JSONL item at line \(index + 1)") }
        }
    }

    /// Resolve relative to an already opened directory. Reject symlinks in every
    /// component, including a link swapped in between inspection and open.
    static func read(_ name: String, in root: URL?) throws -> [Line] {
        guard let root else { throw JobIssue("Named plans require a configured plans directory") }
        guard !name.hasPrefix("/"), !name.utf8.contains(0),
              !name.split(separator: "/").contains(".."),
              name.hasSuffix(".json") || name.hasSuffix(".jsonl") else {
            throw JobIssue("Expected a relative .json or .jsonl plan under the plans directory")
        }
        let dir = open(root.path, O_RDONLY | O_DIRECTORY | O_CLOEXEC)
        guard dir >= 0 else { throw JobIssue("Cannot open the configured plans directory") }
        defer { close(dir) }
        let fd = openat(dir, name, O_RDONLY | O_NOFOLLOW_ANY | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else { throw JobIssue("Cannot open that plan under the plans directory, symlinks are disabled") }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        defer { try? handle.close() }
        var detail = stat()
        guard fstat(fd, &detail) == 0, detail.st_mode & S_IFMT == S_IFREG,
              detail.st_size <= maxBytes else { throw JobIssue("Expected a regular plan file of at most 8 MiB") }
        return try decode(handle.read(upToCount: maxBytes + 1) ?? Data())
    }
}
