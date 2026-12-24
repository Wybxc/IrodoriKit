import CryptoKit
import Foundation

public struct DecoderProfile: Codable, Sendable {
    public let kind: AudioDecoder
    public let sampleRate: Int
    public let version: String?
    public let graphs: [String]
    public let stage3Windows: [Int]
    public var supportsGPUDecode: Bool { kind == .standard }
}

/// A local decoder. No home directory, network or TTS checkpoint is consulted.
public struct DecoderAssets: Sendable {
    public let directory: URL
    public let profile: DecoderProfile
    public var kind: AudioDecoder { profile.kind }
    public var revision: String? { profile.version }
    public let fingerprint: String?

    private struct Manifest: Decodable {
        let schema_version, sample_rate: Int
        let id, version, type, precision, fingerprint: String
        let stage3_windows: [Int]
        let files: [String: String]
    }

    package static func installHint(for kind: AudioDecoder) -> String {
        kind == .standard
            ? "Extract https://huggingface.co/wybxc/IrodoriKit-DACVAE-CoreML (archives/standard-macos.tar.gz) into $IRODORI_HOME/assets/decoder or set --codec DIR."
            : "Install the Fast Decoder or set --codec DIR. See https://github.com/Wybxc/IrodoriKit/blob/main/Docs/Models/Setup.md"
    }

    public init(directory: URL, kind: AudioDecoder? = nil) throws {
        let inferred: AudioDecoder = CodecAssets.standard.missing(in: directory).isEmpty ? .standard :
            (CodecAssets.fast.missing(in: directory).isEmpty ? .fast : .standard)
        try self.init(directory: directory, kind: kind ?? inferred, cache: FileDigests())
    }

    init(directory root: URL, kind: AudioDecoder, cache: FileDigests) throws {
        let codec = CodecAssets(kind)
        let folder = codec.folder(in: root)
        if let missing = codec.missing(in: root).first {
            throw IrodoriTTSError.weights("Missing \(missing) in \(root.path). \(Self.installHint(for: kind))")
        }
        let small = codec.hasSmallStage3(in: folder)
        let graphs = codec.graphs + (small ? [CodecAssets.smallStage3] : [])
        var version: String?
        var identity: String?
        if let file = codec.manifest(in: root) {
            let m: Manifest
            do { m = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: file)) }
            catch { throw IrodoriTTSError.weights("Invalid decoder manifest at \(file.path)") }
            guard m.schema_version == 1, m.id == "irodorikit-dacvae-coreml", !m.version.isEmpty,
                  m.type == "standard", m.sample_rate == 48000, m.precision == "fp16",
                  small, m.stage3_windows == [576, 1536] else {
                throw IrodoriTTSError.weights("Unsupported decoder manifest at \(file.path)")
            }
            // Resolve only the known graph files, never paths supplied by a manifest.
            let names = graphs.flatMap { graph in
                (CodecAssets.required + CodecAssets.optional).map { "standard/\(graph).mlmodelc/\($0)" }
            }.sorted()
            guard Set(names) == Set(m.files.keys) else {
                throw IrodoriTTSError.weights("Incomplete decoder file list in \(file.path)")
            }
            var records = ""
            for name in names {
                let url = file.deletingLastPathComponent().appending(path: name)
                guard let hash = cache.digest(of: url), hash == m.files[name] else {
                    throw IrodoriTTSError.weights("Decoder checksum mismatch for \(name)")
                }
                records += "\(hash)  \(name)\n"
            }
            let hash = SHA256.hash(data: Data(records.utf8)).map { String(format: "%02x", $0) }.joined()
            guard hash == m.fingerprint else { throw IrodoriTTSError.weights("Decoder fingerprint mismatch") }
            version = m.version
            identity = hash
        }
        directory = folder
        fingerprint = identity
        profile = DecoderProfile(kind: kind, sampleRate: kind.sampleRate, version: version, graphs: graphs,
                                 stage3Windows: kind == .fast ? [] : (small ? [576, 1536] : [1536]))
    }
}

extension EngineOptions {
    package func decoderAssets() throws -> DecoderAssets {
        try DecoderAssets(directory: codec, kind: decoder, cache: fileDigests)
    }
}
