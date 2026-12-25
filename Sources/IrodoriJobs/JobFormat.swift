import Foundation
import IrodoriKit

/// v2 requires a single typed voice source on resolved takes.
public enum JobSchemaVersion: Int, Codable, Sendable {
    case v2 = 2

    static let incompatible = JobIssue(
        "Unsupported job schema_version. Finish with the original runtime or resubmit the script with a new request_id.")

    public init(from decoder: Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(Int.self)
        guard let version = Self(rawValue: raw) else { throw Self.incompatible }
        self = version
    }
}

/// Model files are identified by revision. Only the recordings and PEFT files
/// actually used by a plan have content digests. A missing file can be restored
/// for a retry without invalidating the identities that were already known.
public struct AssetRevisions: Codable, Sendable, Equatable {
    public let runtimeVersion: String
    public let tokenizerRevision: String
    public let decoderRevision: String
    public let encoderRevision: String?
    public let voiceSHA256: [String: String]

    init(_ options: ServiceConfiguration, decoderID: String?, files: [String: URL], usesEncoder: Bool) {
        // Build metadata distinguishes command previews with the same rendering runtime.
        runtimeVersion = String(IrodoriRuntime.version.prefix { $0 != "+" })
        tokenizerRevision = options.tokenizerRevision
        decoderRevision = decoderID ?? options.decoderRevision
        encoderRevision = usesEncoder ? options.engine.referenceEncoderRevision : nil
        voiceSHA256 = files.compactMapValues { options.engine.fileDigests.digest(of: $0) }
    }

    func matches(_ current: Self) -> Bool {
        runtimeVersion == current.runtimeVersion &&
        tokenizerRevision == current.tokenizerRevision &&
        decoderRevision == current.decoderRevision &&
        encoderRevision == current.encoderRevision &&
        voiceSHA256.allSatisfy { current.voiceSHA256[$0.key] == $0.value }
    }

    private enum CodingKeys: String, CodingKey {
        case runtimeVersion = "runtime_version"
        case tokenizerRevision = "tokenizer_revision"
        case decoderRevision = "decoder_revision"
        case encoderRevision = "encoder_revision"
        case voiceSHA256 = "voice_sha256"
    }
}
