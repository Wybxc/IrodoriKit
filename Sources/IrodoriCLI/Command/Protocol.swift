import Darwin
import Foundation
import IrodoriJobs
import IrodoriKit

/// Some Core ML diagnostics go straight to stdout, even after the last
/// prediction. Reserve the original stream for protocol data before loading
/// models and send incidental framework output to stderr for this command.
package func reserveJSONOutput() throws -> FileHandle {
    let fd = fcntl(STDOUT_FILENO, F_DUPFD_CLOEXEC, 3)
    guard fd >= 0 else { throw Usage("Cannot reserve stdout for JSON") }
    guard dup2(STDERR_FILENO, STDOUT_FILENO) >= 0 else {
        close(fd)
        throw Usage("Cannot route diagnostics to stderr")
    }
    return FileHandle(fileDescriptor: fd, closeOnDealloc: true)
}

package struct ShortBatch: Codable, Sendable {
    package let items: [Line]
    package let mode: BatchMode?
    package init(items: [Line], mode: BatchMode?) {
        self.items = items
        self.mode = mode
    }
}

package struct JobID: Codable, Sendable {
    package let job_id: String
    package init(_ id: String) { job_id = id }
}

/// Keep the established flat CLI/MCP response while the service has no transport.
package struct Inventory: Codable, Sendable {
    package static let shortLimit = 32
    let info: ServiceInfo
    let connection: String
    let maxBatch: Int
    let paths: [String: String]?

    package init(_ info: ServiceInfo, connection: String, local: ServiceConfiguration? = nil) {
        self.info = info
        self.connection = connection
        maxBatch = Self.shortLimit
        paths = local.map { config in
            let engine = config.engine
            return [
                "model": engine.checkpointFile.path,
                "tokenizer": engine.tokenizerDirectory.path,
                "codec": CodecAssets(engine.decoder).folder(in: engine.codec).path,
                "encoder": engine.referenceEncoder.map { CodecAssets.reference.folder(in: $0).path },
                "output": config.output.path,
            ].compactMapValues { $0 }
        }
    }

    private enum CodingKeys: CodingKey { case connection, maxBatch, paths }

    package init(from decoder: Decoder) throws {
        info = try ServiceInfo(from: decoder)
        let values = try decoder.container(keyedBy: CodingKeys.self)
        connection = try values.decode(String.self, forKey: .connection)
        maxBatch = try values.decode(Int.self, forKey: .maxBatch)
        paths = try values.decodeIfPresent([String: String].self, forKey: .paths)
    }

    package func encode(to encoder: Encoder) throws {
        try info.encode(to: encoder)
        var values = encoder.container(keyedBy: CodingKeys.self)
        try values.encode(connection, forKey: .connection)
        try values.encode(maxBatch, forKey: .maxBatch)
        try values.encodeIfPresent(paths, forKey: .paths)
    }
}
