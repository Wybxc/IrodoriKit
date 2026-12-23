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
    package let modelID: String?
    package init(items: [Line], mode: BatchMode?, modelID: String? = nil) {
        self.items = items
        self.mode = mode
        self.modelID = modelID
    }
    private enum CodingKeys: String, CodingKey { case items, mode, modelID = "model_id" }
}

package struct LoadModel: Codable, Sendable {
    package let modelID, path, revision: String?

    package init(modelID: String?, path: String?, revision: String? = nil) {
        self.modelID = modelID
        self.path = path
        self.revision = revision
    }

    private enum CodingKeys: String, CodingKey {
        case modelID = "model_id", path, revision = "model_revision"
    }

    package func load(on service: InferenceService) async throws -> ServiceInfo {
        if let modelID, path == nil, revision == nil { return try await service.loadModel(modelID) }
        guard modelID == nil, let path, path.hasPrefix("/"), !path.utf8.contains(0) else {
            throw Usage("Supply either model_id or an absolute local path. model_revision applies only to path.")
        }
        return try await service.loadModel(at: URL(fileURLWithPath: path), revision: revision ?? "local")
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
    let delivery: DeliveryGuide?

    package init(_ info: ServiceInfo, connection: String, local: ServiceConfiguration? = nil) {
        self.info = info
        self.connection = connection
        maxBatch = Self.shortLimit
        delivery = DeliveryGuide.forVersion(info.modelVersion)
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

    private enum CodingKeys: CodingKey { case connection, maxBatch, paths, delivery }

    package init(from decoder: Decoder) throws {
        info = try ServiceInfo(from: decoder)
        let values = try decoder.container(keyedBy: CodingKeys.self)
        connection = try values.decode(String.self, forKey: .connection)
        maxBatch = try values.decode(Int.self, forKey: .maxBatch)
        paths = try values.decodeIfPresent([String: String].self, forKey: .paths)
        delivery = try values.decodeIfPresent(DeliveryGuide.self, forKey: .delivery)
    }

    package func encode(to encoder: Encoder) throws {
        try info.encode(to: encoder)
        var values = encoder.container(keyedBy: CodingKeys.self)
        try values.encode(connection, forKey: .connection)
        try values.encode(maxBatch, forKey: .maxBatch)
        try values.encodeIfPresent(paths, forKey: .paths)
        try values.encodeIfPresent(delivery, forKey: .delivery)
    }
}
