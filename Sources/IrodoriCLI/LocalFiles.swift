import Foundation
import IrodoriCommand
import IrodoriJobs
import IrodoriKit

func setupSummary(_ options: ServiceConfiguration, _ report: AssetReport) -> String {
    let engine = options.engine
    let codec = CodecAssets(engine.decoder)
    var lines = [
        "Model ID     \(options.modelID)",
        "Checkpoint   \(engine.checkpointFile.path)",
        "Tokenizer    \(engine.tokenizerDirectory.path)",
        "Decoder      \(codec.folder(in: engine.codec).path) (\(engine.decoder.sampleRate) Hz)",
        "Output       \(options.output.path)",
    ]
    lines.append("Source       \(engine.decoderSource)")
    if let assets = try? engine.decoderAssets(), let version = assets.revision, let digest = assets.fingerprint {
        lines.append("Asset        \(version) (SHA-256 \(digest))")
    }
    if engine.decoder == .standard {
        let width = codec.hasSmallStage3(in: codec.folder(in: engine.codec)) ? 576 : 1536
        lines.append("Stage 3      ANE window \(width), GPU target \(engine.gpuDecodeFraction.formatted(.percent))")
    }
    if let root = engine.referenceEncoder { lines.append("Encoder      \(CodecAssets.reference.folder(in: root).path)") }
    if let profile = report.profile {
        lines.append("Codec        \(profile.codecID.rawValue)")
        lines.append("Generator    \(profile.generator.rawValue) (\(profile.samplingSteps) steps)")
    }
    if let stored = report.precision {
        lines.append("Weights      \(stored) on disk, \(engine.dtype?.rawValue ?? stored) in memory")
    }
    if let issue = report.issue { lines.append(issue) }
    if !report.missing.isEmpty {
        lines.append("Missing      " + report.missing.joined(separator: "\n             "))
        if report.missing.contains(where: { $0.hasPrefix(engine.decoder.rawValue + "/") }) {
            lines.append(DecoderAssets.installHint(for: engine.decoder))
        }
        lines.append("See https://github.com/Wybxc/IrodoriKit/blob/main/Docs/Models/Setup.md")
    } else if report.issue == nil {
        lines.append("Required files found. Use irodori speak with the same model options to test synthesis.")
    }
    return lines.joined(separator: "\n") + "\n"
}

/// Preparation never opens a service, a job store or a generation checkpoint.
func prepareAssets(_ args: [String]) throws {
    guard let kind = args.first, ["decoder", "encoder"].contains(kind) else {
        throw Usage("Use prepare decoder or prepare encoder with --input DIR")
    }
    var args = args.dropFirst().makeIterator()
    var flags = [String: String]()
    while let flag = args.next() {
        guard ["--input", "--output", "--type"].contains(flag),
              let value = args.next(), !value.isEmpty, !value.hasPrefix("--"),
              flags.updateValue(value, forKey: flag) == nil else {
            throw Usage("Unknown, repeated or incomplete prepare option: \(flag)")
        }
    }
    guard let input = flags["--input"] else { throw Usage("Provide --input DIR with the local Core ML graphs") }
    let assets: CodecAssets
    if kind == "encoder" {
        guard flags["--type"] == nil else { throw Usage("Only prepare decoder accepts --type") }
        assets = .reference
    } else {
        guard let decoder = AudioDecoder(rawValue: flags["--type"] ?? "standard") else {
            throw Usage("Use --type standard or fast")
        }
        assets = CodecAssets(decoder)
    }
    let destination = flags["--output"].map { URL(fileURLWithPath: $0, isDirectory: true) }
        ?? CommandPaths.assets.appending(path: kind == "decoder" ? "decoder/" + assets.rawValue : "reference")
    let source = URL(fileURLWithPath: input, isDirectory: true)
    guard assets.manifest(in: source) == nil else {
        throw Usage("This decoder is already packaged. Extract the entire archive under assets/decoder or use --codec DIR.")
    }
    try assets.prepare(from: source, to: destination)
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
    let result = ["type": assets.rawValue, "path": destination.standardizedFileURL.path]
    print(String(decoding: try encoder.encode(result), as: UTF8.self))
}

func wavDestination(_ path: String) throws -> URL {
    let url = URL(fileURLWithPath: path).standardizedFileURL
    guard url.pathExtension.lowercased() == "wav" else { throw Usage("Use --out FILE.wav for a single WAV") }
    guard !FileManager.default.fileExists(atPath: url.path) else { throw Usage("File exists: \(url.path)") }
    return url
}

func playWAV(_ path: String) throws {
    let player = Process()
    player.executableURL = URL(fileURLWithPath: "/usr/bin/afplay")
    player.arguments = [path]
    player.standardInput = FileHandle.nullDevice
    try player.run()
    player.waitUntilExit()
    guard player.terminationStatus == 0 else {
        throw Usage("Playback failed. The WAV was saved at \(path)")
    }
}
