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

package struct RegisterModel: Codable, Sendable {
    package let path: String
    package let revision, label: String?

    package init(path: String, revision: String? = nil, label: String? = nil) {
        self.path = path
        self.revision = revision
        self.label = label
    }

    package init(from decoder: Decoder) throws {
        // The SDK decodes arguments without enforcing additionalProperties.
        // Never drop a misspelled revision or accept a caller-assigned ID.
        enum Keys: String, CodingKey { case path, revision, label, modelID = "model_id", modelRevision = "model_revision" }
        let fields = try decoder.container(keyedBy: Keys.self)
        guard !fields.contains(.modelID), !fields.contains(.modelRevision) else {
            throw Usage("Register with path and optional revision and label. The service assigns the model_id.")
        }
        path = try fields.decode(String.self, forKey: .path)
        revision = try fields.decodeIfPresent(String.self, forKey: .revision)
        label = try fields.decodeIfPresent(String.self, forKey: .label)
    }

    package func register(on service: InferenceService) async throws -> ModelInfo {
        guard path.hasPrefix("/"), !path.utf8.contains(0) else {
            throw Usage("Supply an absolute local checkpoint path on the server's Mac.")
        }
        return try await service.registerModel(at: URL(fileURLWithPath: path), revision: revision ?? "local", label: label)
    }
}

package struct JobID: Codable, Sendable {
    package let job_id: String
    package init(_ id: String) { job_id = id }
}

/// The public protocol has two shapes. An overview carries service state and
/// compact model entries. Details describe exactly one model, even on registration.
package enum Inventory: Encodable, Sendable {
    package static let shortLimit = 32
    case overview(ServiceInfo, connection: String)
    case model(ModelInfo, local: ServiceConfiguration? = nil)

    private enum Key: String, CodingKey {
        case defaultModelID = "default_model_id", models, service
        case loadedModelID = "loaded_model_id", loadingModelID = "loading_model_id"
        case connection, maxBatch, paths, delivery
    }

    package func encode(to encoder: Encoder) throws {
        var root = encoder.container(keyedBy: Key.self)
        switch self {
        case .overview(let info, let connection):
            try root.encode(info.defaultModelID, forKey: .defaultModelID)
            try root.encode(info.models, forKey: .models)
            let nested = root.superEncoder(forKey: .service)
            try info.service.encode(to: nested)
            var service = nested.container(keyedBy: Key.self)
            if info.service.loadedModelID == nil { try service.encodeNil(forKey: .loadedModelID) }
            if info.service.loadingModelID == nil { try service.encodeNil(forKey: .loadingModelID) }
            try service.encode(connection, forKey: .connection)
            try service.encode(Self.shortLimit, forKey: .maxBatch)
        case .model(let info, let local):
            try info.encode(to: encoder)
            try root.encodeIfPresent(DeliveryGuide.forVersion(info.modelVersion, supportsVoiceDesign: info.supportsVoiceDesign), forKey: .delivery)
            if let local {
                let engine = local.engine
                let paths: [String: String?] = [
                    "model": engine.checkpointFile.path,
                    "tokenizer": engine.tokenizerDirectory.path,
                    "codec": CodecAssets(engine.decoder).folder(in: engine.codec).path,
                    "encoder": engine.referenceEncoder.map { CodecAssets.reference.folder(in: $0).path },
                    "output": local.output.path,
                ]
                try root.encode(paths.compactMapValues { $0 }, forKey: .paths)
            }
        }
    }
}
