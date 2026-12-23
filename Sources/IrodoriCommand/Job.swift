import CryptoKit
import Foundation
import IrodoriKit

package struct StatusQuery: Codable, Sendable {
    package var job_id: String
    package var after, limit, wait_ms: Int?
    package init(_ id: String, after: Int? = nil, limit: Int? = nil, wait: Int? = nil) {
        job_id = id
        self.after = after
        self.limit = limit
        wait_ms = wait
    }

    func validate() throws {
        guard (0...Plans.maxItems).contains(after ?? 0), (1...128).contains(limit ?? 32),
              (0...30000).contains(wait_ms ?? 0) else {
            throw Usage("Expected a nonnegative cursor, limit 1...128 and wait_ms 0...30000")
        }
    }
}

package struct JobID: Codable, Sendable {
    package let job_id: String
    package init(_ id: String) { job_id = id }
}

package enum JobState: String, Codable, Sendable {
    case queued, running, cancelling, completed, completed_with_errors, failed, cancelled, blocked

    package var finished: Bool {
        switch self {
        case .queued, .running, .cancelling: false
        case .completed, .completed_with_errors, .failed, .cancelled, .blocked: true
        }
    }
}

package struct JobError: Codable, Sendable {
    package let code: String
    package let message: String
    package let retryable: Bool

    static func inference(_ error: Error) -> Self {
        let message = error.localizedDescription
        if let failure = error as? IrodoriTTSError {
            switch failure {
            case .tokenizer: return .init(code: "invalid_text", message: message, retryable: false)
            case .weights: return .init(code: "invalid_weights", message: message, retryable: false)
            case .generation: break
            }
        }
        if (error as? CocoaError)?.code == .fileReadNoSuchFile {
            return .init(code: "missing_asset", message: message, retryable: true)
        }
        return .init(code: "inference", message: message, retryable: true)
    }
}

package struct JobEvent: Codable, Sendable {
    package enum State: String, Codable, Sendable { case ready, failed, cancelled }
    package let seq: Int
    package let index: Int
    package let line_id, take_id: String
    package let id: String?
    package let state: State
    package let file: String?
    package let frames: Int?
    package let error: JobError?
}

package struct JobStatus: Codable, Sendable {
    package let job_id: String
    package let request_id, parent_job_id, retry_of: String?
    package let directory, results: String
    package var manifest: String?
    package let total, sample_rate: Int
    package let mode: BatchMode
    package let order: JobOrder
    package var state: JobState
    package var ready = 0, failed = 0, cancelled = 0
    package var error: JobError?
    package var next_cursor = 0
    package var has_more = false
    package var events = [JobEvent]()

    mutating func record(_ event: JobEvent) {
        has_more = true
        switch event.state {
        case .ready: ready += 1
        case .failed: failed += 1
        case .cancelled: cancelled += 1
        }
    }

    func page(_ log: [JobEvent], _ query: StatusQuery) throws -> Self {
        let start = query.after ?? 0
        guard start <= log.count else { throw Usage("Cursor is beyond the end of this job's event log") }
        let end = min(start + (query.limit ?? 32), log.count)
        var page = self
        page.next_cursor = end
        page.has_more = end < log.count
        page.events = Array(log[start..<end])
        return page
    }
}

struct Take: Codable, Sendable {
    let line_id, take_id: String
    let source: Line
    let speaker_version: String?
    let effective: SpeechRequest?
    let error: JobError?

    init(_ line: Line, at index: Int, options: Options) {
        source = line
        line_id = line.line_id ?? line.id ?? String(index)
        take_id = line.take_id ?? "A"
        speaker_version = line.speaker.flatMap { options.speakerVersions[$0] }
        do {
            let request = try line.resolve(in: options)
            try request.validate(options.engine)
            effective = request
            error = nil
        } catch {
            self.error = JobError(code: "invalid_item", message: error.localizedDescription, retryable: false)
            effective = nil
        }
    }
}

struct Configuration: Codable, Sendable, Equatable {
    let model_revision, precision: String
    let decoder: AudioDecoder
    let bindings: String

    init(options: Options, lines: [Line]) throws {
        model_revision = options.revision
        precision = options.precision
        decoder = options.engine.decoder
        // Only the aliases in this plan participate. A revision change is
        // explicit. No probing, hashing or reading model files at submission.
        var aliases = [String: String]()
        let engine = options.engine
        aliases["model"] = engine.model.standardizedFileURL.path
        aliases["codec"] = engine.codec.standardizedFileURL.path
        for line in lines {
            let speaker = line.speaker.flatMap { options.speakers[$0] }
            if let name = line.speaker, let speaker, aliases["speaker/" + name] == nil {
                aliases["speaker/" + name] = try JobJSON.key(speaker)
            }
            if let name = line.adapter ?? speaker?.adapter {
                aliases["adapter/" + name] = engine.adapters[name]?.standardizedFileURL.path
            }
            if let name = line.reference ?? (line.voice == nil ? speaker?.reference : nil) {
                aliases["reference/" + name] = engine.references[name]?.standardizedFileURL.path
                aliases["encoder"] = engine.referenceEncoder?.standardizedFileURL.path
            }
        }
        bindings = try JobJSON.key(aliases)
    }
}

struct JobPlan: Codable, Sendable {
    let configuration: Configuration
    let mode: BatchMode
    let order: JobOrder
    let analyze: Bool
    let parent_job_id, retry_of: String?
    let items: [Take]

    init(_ request: Submission, lines: [Line], options: Options) throws {
        guard (1...Plans.maxItems).contains(lines.count) else { throw Usage("Expected 1...4096 items") }
        configuration = try Configuration(options: options, lines: lines)
        mode = request.mode ?? options.mode
        order = request.order ?? .input
        analyze = request.analyze ?? false
        parent_job_id = request.parent_job_id
        retry_of = request.retry_of
        var identities = Set<[String]>()
        items = try lines.enumerated().map { index, line in
            let item = Take(line, at: index, options: options)
            let key = [item.line_id, item.take_id]
            guard key.allSatisfy({ !$0.isEmpty && $0.utf8.count <= 128 }),
                  identities.insert(key).inserted else {
                throw Usage("Each (line_id, take_id) pair must be unique and nonempty, up to 128 bytes each")
            }
            return item
        }
    }

    func pending(excluding completed: Set<Int>) -> [Int] {
        let pending = items.indices.filter { !completed.contains($0) }
        guard order == .adapter else { return pending }
        // Keep both groups and their members in order of first appearance.
        var positions = [String: Int]()
        var groups = [[Int]]()
        for index in pending {
            let key = items[index].effective?.adapter ?? ""
            if let position = positions[key] {
                groups[position].append(index)
            } else {
                positions[key] = groups.count
                groups.append([index])
            }
        }
        return groups.flatMap { $0 }
    }
}

enum JobJSON {
    static func data(_ value: some Encodable) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        return try encoder.encode(value)
    }

    static func key(_ value: some Encodable) throws -> String {
        SHA256.hash(data: try data(value)).map { String(format: "%02x", $0) }.joined()
    }

    static func write(_ value: some Encodable, to url: URL) throws {
        try data(value).write(to: url, options: .atomic)
    }

    static func read<T: Decodable>(_ type: T.Type, _ url: URL) throws -> T {
        try JSONDecoder().decode(type, from: Data(contentsOf: url))
    }
}
