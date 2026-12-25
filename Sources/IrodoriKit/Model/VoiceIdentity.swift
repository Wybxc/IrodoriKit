import CryptoKit
import Darwin
import Foundation
import Synchronization

/// Reuse digests across models and calls until the underlying file changes.
/// This cache covers voice files and manifest-backed graphs, never TTS checkpoints.
package final class FileDigests: Sendable {
    private struct Stamp: Equatable {
        let device: dev_t
        let inode: ino_t
        let size: off_t
        let changed, nanoseconds: Int

        init?(_ file: URL) {
            var info = stat()
            guard stat(file.path, &info) == 0, info.st_mode & S_IFMT == S_IFREG else { return nil }
            device = info.st_dev
            inode = info.st_ino
            size = info.st_size
            changed = info.st_ctimespec.tv_sec
            nanoseconds = info.st_ctimespec.tv_nsec
        }
    }

    private let entries = Mutex<[URL: (Stamp, String)]>([:])

    package func digest(of file: URL) -> String? {
        guard let stamp = Stamp(file) else { return nil }
        if let cached = entries.withLock({ $0[file] }), cached.0 == stamp { return cached.1 }
        guard let bytes = try? Data(contentsOf: file, options: .mappedIfSafe) else { return nil }
        let digest = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
        entries.withLock { $0[file] = (stamp, digest) }
        return digest
    }
}

/// Only the normalized DACVAE latent is reusable. The speaker network runs
/// again under the current adapter. Cache failures never invalidate synthesis.
struct ReferenceFeatures {
    private let file: URL
    private let spec: CodecSpec
    private let limit: Int

    init(directory: URL, digest: String, encoder: URL, revision: String, config: IrodoriTTSConfig) {
        spec = config.codec
        limit = config.referenceFrames
        let settings = config.sampler
        let level = settings.refNormalizeDB.map { String($0.bitPattern) } ?? "none"
        let source = revision == "local" ? encoder.standardizedFileURL.path : revision
        let key = "v3/\(spec.id.rawValue)/\(config.maxReferenceSeconds)/\(digest)/\(level)/\(settings.refEnsureMax)/\(source)"
        let name = SHA256.hash(data: Data(key.utf8)).map { String(format: "%02x", $0) }.joined()
        file = directory.appending(path: spec.id.rawValue + "/v3/" + name + ".json")
    }

    func read() -> [Float]? {
        guard let data = try? Data(contentsOf: file),
              let values = try? JSONDecoder().decode([Float].self, from: data),
              (1...limit).contains(values.count / spec.latentDimension), values.count.isMultiple(of: spec.latentDimension) else { return nil }
        return values
    }

    func save(_ values: [Float]) {
        try? FileManager.default.createDirectory(at: file.deletingLastPathComponent(),
                                                 withIntermediateDirectories: true,
                                                 attributes: [.posixPermissions: 0o700])
        try? JSONEncoder().encode(values).write(to: file, options: .atomic)
    }
}
