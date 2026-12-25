import Darwin
import Foundation
import IrodoriKit

public struct Speaker: Codable, Sendable {
    public let references: [String]?
    public let embedding: String?
    public let version: String?
    public let adapter, reference, caption, voice, style: String?
    public let seconds: Float?
    public let seed: Int?

    public init(version: String? = nil, adapter: String? = nil, reference: String? = nil, references: [String]? = nil, embedding: String? = nil,
                caption: String? = nil, voice: String? = nil, style: String? = nil, seconds: Float? = nil, seed: Int? = nil) {
        self.version = version
        self.adapter = adapter
        self.reference = reference
        self.references = references
        self.embedding = embedding
        self.caption = caption
        self.voice = voice
        self.style = style
        self.seconds = seconds
        self.seed = seed
    }
}

/// Shared by short calls, JSON arrays, JSON Lines and durable jobs.
public struct Line: Codable, Sendable {
    // Decode absent text as a per-item problem so neighbouring takes survive.
    public var clearVoice: Bool?
    public var references: [String]?
    public var embedding: String?
    public var split: TextSplit?
    public var continuation: AudioContinuation?
    public var text: String?
    public var id, lineID, takeID, speaker, reading: String?
    public var caption, voice, style, adapter, reference: String?
    public var seed: Int?
    public var seconds: Float?

    public init(text: String, id: String? = nil, lineID: String? = nil, takeID: String? = nil,
                speaker: String? = nil, reading: String? = nil, caption: String? = nil, voice: String? = nil, style: String? = nil,
                adapter: String? = nil, reference: String? = nil, references: [String]? = nil, embedding: String? = nil, continuation: AudioContinuation? = nil,
                clearVoice: Bool? = nil, split: TextSplit? = nil, seed: Int? = nil, seconds: Float? = nil) {
        self.clearVoice = clearVoice
        self.split = split
        self.continuation = continuation
        self.text = text
        self.id = id
        self.lineID = lineID
        self.takeID = takeID
        self.speaker = speaker
        self.reading = reading
        self.caption = caption
        self.voice = voice
        self.style = style
        self.adapter = adapter
        self.reference = reference
        self.references = references
        self.embedding = embedding
        self.seed = seed
        self.seconds = seconds
    }

    public init(from decoder: Decoder) throws {
        enum Scope: String, CodingKey { case modelID = "model_id" }
        let scope = try decoder.container(keyedBy: Scope.self)
        guard !scope.contains(.modelID) else {
            throw JobIssue("Set model_id once on the request, outside items. Submit different models separately.")
        }
        try self.init(fieldsFrom: decoder)
    }

    // The single-clip tool flattens a line and its request options into one object.
    package init(fieldsFrom decoder: Decoder) throws {
        let fields = try decoder.container(keyedBy: CodingKeys.self)
        text = try fields.decodeIfPresent(String.self, forKey: .text)
        id = try fields.decodeIfPresent(String.self, forKey: .id)
        lineID = try fields.decodeIfPresent(String.self, forKey: .lineID)
        takeID = try fields.decodeIfPresent(String.self, forKey: .takeID)
        speaker = try fields.decodeIfPresent(String.self, forKey: .speaker)
        reading = try fields.decodeIfPresent(String.self, forKey: .reading)
        caption = try fields.decodeIfPresent(String.self, forKey: .caption)
        voice = try fields.decodeIfPresent(String.self, forKey: .voice)
        style = try fields.decodeIfPresent(String.self, forKey: .style)
        adapter = try fields.decodeIfPresent(String.self, forKey: .adapter)
        clearVoice = try fields.decodeIfPresent(Bool.self, forKey: .clearVoice)
        split = try fields.decodeIfPresent(TextSplit.self, forKey: .split)
        continuation = try fields.decodeIfPresent(AudioContinuation.self, forKey: .continuation)
        references = try fields.decodeIfPresent([String].self, forKey: .references)
        embedding = try fields.decodeIfPresent(String.self, forKey: .embedding)
        reference = try fields.decodeIfPresent(String.self, forKey: .reference)
        seed = try fields.decodeIfPresent(Int.self, forKey: .seed)
        seconds = try fields.decodeIfPresent(Float.self, forKey: .seconds)
    }

    func validated(in options: ServiceConfiguration, capabilities: ModelCapabilities?) throws -> SpeechRequest {
        let request = try resolve(in: options)
        try request.validate(options.engine)
        try capabilities?.validate(request)
        return request
    }

    public func resolve(in options: ServiceConfiguration) throws -> SpeechRequest {
        let defaults = try speaker.map { key in
            guard let value = options.speakers[key] else { throw JobIssue("Unknown speaker alias") }
            return value
        }
        guard let text, !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              text.utf8.count <= 196608 else { throw JobIssue("Expected nonblank text up to 196608 bytes") }
        func source(_ description: String?, _ one: String?, _ clips: [String]?, _ file: String?) throws -> VoiceSource? {
            let sources: [VoiceSource] = [
                description.map(VoiceSource.description), one.map { .recordings([$0]) },
                clips.map(VoiceSource.recordings), file.map(VoiceSource.embedding)
            ].compactMap { $0 }
            guard sources.count <= 1 else { throw JobIssue("Choose only one of voice, reference, references, embedding") }
            return sources.first
        }
        var identity = try source(voice, reference, references, embedding)
        if clearVoice == true {
            guard identity == nil else { throw JobIssue("Do not combine clear_voice with a voice source") }
        } else if identity == nil, let defaults {
            identity = try source(defaults.voice, defaults.reference, defaults.references, defaults.embedding)
        }
        return SpeechRequest(text: reading ?? text, id: id, caption: caption ?? defaults?.caption,
                             voice: identity,
                             style: style ?? defaults?.style, adapter: adapter ?? defaults?.adapter,
                             continuation: continuation, split: split, seed: seed ?? defaults?.seed ?? 0,
                             seconds: seconds ?? defaults?.seconds)
    }

    private enum CodingKeys: String, CodingKey {
        case text, id, speaker, reading, caption, voice, style, adapter, reference, references, embedding, continuation, split, seed, seconds
        case clearVoice = "clear_voice"
        case lineID = "line_id"
        case takeID = "take_id"
    }
}

public enum JobOrder: String, Codable, Sendable {
    case input, adapter
}

public struct Submission: Codable, Sendable {
    public var items: [Line]?
    public var modelID: String?
    public var plan, requestID, parentJobID, retryOf: String?
    public var mode: BatchMode?
    public var order: JobOrder?
    public var analyze: Bool?

    public init(items: [Line]? = nil, plan: String? = nil, requestID: String? = nil,
                parentJobID: String? = nil, retryOf: String? = nil, mode: BatchMode? = nil,
                order: JobOrder? = nil, analyze: Bool? = nil, modelID: String? = nil) {
        self.items = items
        self.modelID = modelID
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
        case modelID = "model_id"
        case requestID = "request_id"
        case parentJobID = "parent_job_id"
        case retryOf = "retry_of"
    }

    /// Materialize only caller input. Never consult the model catalog, speakers,
    /// a parent job or service defaults to identify a replay.
    func input(in directory: URL?) throws -> Self {
        let sources = [items != nil, plan != nil, retryOf != nil]
        guard sources.filter({ $0 }).count == 1 else {
            throw JobIssue("Provide exactly one of items, plan or retry_of")
        }
        if retryOf != nil {
            guard modelID == nil, parentJobID == nil, mode == nil, order == nil, analyze == nil else {
                throw JobIssue("retry_of reuses the original settings. For changed takes use parent_job_id.")
            }
            return self
        }
        var input = self
        if let plan {
            input.items = try Plans.read(plan, in: directory)
            input.plan = nil
        }
        input.order = order ?? .input
        input.analyze = analyze ?? false
        return input
    }
}

public enum Plans {
    public static let maxItems = 4096
    public static let maxBytes = 8 * 1024 * 1024

    /// Only a missing source permits replay by the original file reference.
    /// Malformed, oversized and unsafe inputs still fail their normal checks.
    struct Unavailable: LocalizedError {
        var errorDescription: String? { "Named plan unavailable. Check --plans and the relative file name." }
    }

    public static func decode(_ data: Data) throws -> [Line] {
        guard data.count <= maxBytes else { throw JobIssue("Plan exceeds 8 MiB") }
        let decoder = JSONDecoder()
        if data.first(where: { ![9, 10, 13, 32].contains($0) }) == 91 {
            return try decoder.decode([Line].self, from: data)
        }
        return try data.split(separator: 10, omittingEmptySubsequences: false).enumerated().compactMap { index, row in
            if row.allSatisfy({ [9, 13, 32].contains($0) }) { return nil }
            do { return try decoder.decode(Line.self, from: row) }
            catch let issue as JobIssue { throw issue }
            catch { throw JobIssue("Invalid JSONL item at line \(index + 1)") }
        }
    }

    /// Resolve relative to an already opened directory. Reject symlinks in every
    /// component, including a link swapped in between inspection and open.
    static func read(_ name: String, in root: URL?) throws -> [Line] {
        guard !name.hasPrefix("/"), !name.utf8.contains(0),
              !name.split(separator: "/").contains(".."),
              name.hasSuffix(".json") || name.hasSuffix(".jsonl") else {
            throw JobIssue("Expected a relative .json or .jsonl plan under the plans directory")
        }
        guard let root else { throw Unavailable() }
        let dir = open(root.path, O_RDONLY | O_DIRECTORY | O_CLOEXEC)
        if dir < 0 && errno == ENOENT { throw Unavailable() }
        guard dir >= 0 else { throw JobIssue("Cannot open the configured plans directory") }
        defer { close(dir) }
        let fd = openat(dir, name, O_RDONLY | O_NOFOLLOW_ANY | O_NONBLOCK | O_CLOEXEC)
        if fd < 0 && errno == ENOENT { throw Unavailable() }
        guard fd >= 0 else { throw JobIssue("Cannot open that plan under the plans directory, symlinks are disabled") }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        defer { try? handle.close() }
        var detail = stat()
        guard fstat(fd, &detail) == 0, detail.st_mode & S_IFMT == S_IFREG,
              detail.st_size <= maxBytes else { throw JobIssue("Expected a regular plan file of at most 8 MiB") }
        return try decode(handle.read(upToCount: maxBytes + 1) ?? Data())
    }
}
