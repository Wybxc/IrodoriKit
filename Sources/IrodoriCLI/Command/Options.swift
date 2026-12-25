import Foundation
import IrodoriKit
import IrodoriJobs

/// Match the reference FP32 path on GPUs that support TF32. Honor an
/// explicit environment setting and leave the host process of SDK users alone.
package func configureCommandPrecision() {
    setenv("MLX_ENABLE_TF32", "0", 0)
}

package struct Usage: Error, LocalizedError {
    package let errorDescription: String?
    package init(_ message: String) { errorDescription = message }
}

package enum CommandPaths {
    static var home: URL {
        if let path = ProcessInfo.processInfo.environment["IRODORI_HOME"], !path.isEmpty {
            return URL(fileURLWithPath: path, isDirectory: true)
        }
        return URL.applicationSupportDirectory.appending(path: "IrodoriKit")
    }

    package static var assets: URL { home.appending(path: "assets") }

    static func decoder(_ kind: AudioDecoder, explicit: String?) -> (URL, String) {
        if let explicit { return (URL(fileURLWithPath: explicit), "explicit") }
        if let executable = Bundle.main.executableURL?.resolvingSymlinksInPath() {
            let bundled = executable.deletingLastPathComponent().deletingLastPathComponent()
                .appending(path: "assets/decoder")
            if FileManager.default.fileExists(atPath: bundled.appending(path: kind.rawValue).path) {
                return (bundled, "bundled")
            }
        }
        return (assets.appending(path: "decoder"), "user")
    }

    package static func models(_ path: String?) -> URL {
        path.map { URL(fileURLWithPath: $0, isDirectory: true) } ?? home.appending(path: "models")
    }
}

package struct Options: Sendable {
    package let models: ServiceModels
    package let flags: [String: String]
    package var selected: ServiceConfiguration { get throws { try models.resolve(flags["model-id"]) } }
    package let mode: BatchMode
    package let output: URL
    package let hasRegistrations: Bool

    package static let help = """
    --model ID=PATH        Register a checkpoint directory or .safetensors file (repeatable)
    --models DIR           Discover checkpoint folders only (independent of --codec)
    --default-model ID     Use this ID when a request omits model_id
    --tokenizer DIR        Override the tokenizer/ directory
    --dtype fp16|fp32      Cast floating weights at load time (default preserves FP16 or FP32)
    --micro-batch N        Pipeline sampler row limit (1–8, 1 disables grouping)
    --decoder standard|fast  Core ML 48 kHz (default) or 24 kHz
    --gpu-decode FRACTION  Standard Stage 3 GPU share, 0...1 (default 0, rounded to tiles)
                           Optimized graphs, 4–5 s lines: serial M4 0.17, M5 Pro 0.40.
                           Pipeline: RF or M4 0. M5 Pro MF/PDD4 0.30, PDD2 0.40.
                           These suggestions use v5 RF and v4.1 distilled batches.
                           Leave at 0 on untested chips. Shared servers set this at startup.
    --codec DIR            Override bundled or user decoder with a local directory
    --adapter NAME=DIR     Register a PEFT directory (repeatable)
    --embedding NAME=FILE  Register a Speaker Inversion .speaker.safetensors file
    --reference NAME=FILE  Register a 48 kHz recording (repeatable)
    --encoder DIR          Reference encoder folder or local upstream snapshot
    --reference-cache DIR  Persist encoded reference features here (off by default)
    --encoder-revision ID  Label a custom reference encoder
    --speakers FILE        JSON object mapping speaker names to aliases and defaults
    --plans DIR            Allow relative .json and .jsonl plans under this directory
    --model-revision [ID=]REV  Label a model revision in job snapshots (repeatable)
    --tokenizer-revision ID  Override the tokenizer revision (defaults to the model revision)
    --decoder-revision ID  Label a custom decoder revision
    --mode auto|serial|pipeline  Default auto pipelines 2+ standard items, otherwise serial
    --output DIR           Output root (default artifacts/ under the data directory)

    Commands use $IRODORI_HOME or ~/Library/Application Support/IrodoriKit
    """

    package static let serviceHelp = """
    --idle-seconds N       Release the engine after N idle seconds (0 keeps it loaded)
    --queue-limit N        Maximum outstanding jobs, including the active one (default 8)
    """

    package private(set) var recordingNames: [String] = []

    package init(_ args: [String], extra: Set<String> = [], inspectInstallation: Bool = false) throws {
        let common: Set<String> = ["models", "default-model", "decoder", "codec", "output", "mode",
                                   "speakers", "plans", "decoder-revision", "tokenizer-revision",
                                   "reference-cache", "encoder-revision", "encoder", "tokenizer", "dtype", "micro-batch", "gpu-decode"]
        var values = [String: String]()
        var adapters = [String: URL]()
        var embeddings = [String: URL]()
        var references = [String: URL]()
        var named = [String: URL]()
        var revisions = [String: String]()
        var args = args.makeIterator()
        while let arg = args.next() {
            if ["--play", "--clear-voice"].contains(arg), extra.contains(String(arg.dropFirst(2))) {
                guard values.updateValue("true", forKey: String(arg.dropFirst(2))) == nil else { throw Usage("Repeated \(arg)") }
                continue
            }
            guard arg.hasPrefix("--"), let value = args.next(), !value.isEmpty else {
                throw Usage("Expected --option value for \(arg)")
            }
            let key = String(arg.dropFirst(2))
            if extra.contains(key), key == "ref" || key == "ref-wav" {
                if key == "ref" { recordingNames.append(value) }
                else {
                    let alias = "clip-\(recordingNames.count)"
                    guard references.updateValue(URL(fileURLWithPath: value), forKey: alias) == nil else {
                        throw Usage("Conflicting recording alias \(alias)")
                    }
                    recordingNames.append(alias)
                }
            } else if extra.contains(key), key == "continuation-wav" {
                guard values.updateValue("history", forKey: "continuation") == nil,
                      references.updateValue(URL(fileURLWithPath: value), forKey: "history") == nil else {
                    throw Usage("Conflicting continuation recording")
                }
            } else if extra.contains(key), key == "ref-embed" {
                guard values.updateValue("inversion", forKey: "speaker-embedding") == nil,
                      embeddings.updateValue(URL(fileURLWithPath: value), forKey: "inversion") == nil else {
                    throw Usage("Conflicting speaker embedding")
                }
            } else if key == "model-revision" {
                let pair = value.split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false)
                let id = pair.count == 2 ? String(pair[0]) : ""
                guard let label = pair.last, !label.isEmpty, pair.count == 1 || !id.isEmpty,
                      revisions.updateValue(String(label), forKey: id) == nil else {
                    throw Usage("Use --model-revision [ID=]REV once per model")
                }
            } else if key == "adapter" || key == "embedding" || key == "reference" || key == "model" {
                let pair = value.split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false)
                guard pair.count == 2, !pair[0].isEmpty, !pair[1].isEmpty else { throw Usage("Use \(arg) NAME=PATH") }
                let name = String(pair[0])
                let file = URL(fileURLWithPath: String(pair[1]))
                let prior = switch key {
                case "model": named.updateValue(file, forKey: name)
                case "embedding": embeddings.updateValue(file, forKey: name)
                case "adapter": adapters.updateValue(file, forKey: name)
                default: references.updateValue(file, forKey: name)
                }
                if prior != nil { throw Usage("Duplicate \(arg) alias") }
            } else {
                guard common.contains(key) || extra.contains(key), values.updateValue(value, forKey: key) == nil else {
                    throw Usage("Unknown or repeated flag: \(arg)")
                }
            }
        }
        let root = CommandPaths.models(values["models"])
        hasRegistrations = !adapters.isEmpty || !references.isEmpty || !embeddings.isEmpty || !named.isEmpty || !revisions.isEmpty
        let directory = named.isEmpty || values["models"] != nil ? root : nil
        // A local setup check can report missing files before installation.
        // A running server must not advertise an absent checkpoint as a target.
        let inspectDefault = inspectInstallation && named.isEmpty && values["models"] == nil
        var defaultID = values["default-model"]
        if defaultID == nil {
            if named.count == 1 { defaultID = named.keys.first }
            else if named.isEmpty && (inspectDefault ||
                FileManager.default.isReadableFile(atPath: root.appending(path: "fp16/model.safetensors").path)) {
                defaultID = "fp16"
            }
        }
        if let revision = revisions.removeValue(forKey: "") {
            guard let defaultID, revisions.updateValue(revision, forKey: defaultID) == nil else {
                throw Usage("Specify a unique --model-revision ID=REV")
            }
        }
        if let directory {
            if inspectDefault, defaultID == "fp16" {
                named["fp16"] = directory.appending(path: "fp16")
            }
        }
        let dtype = try values["dtype"].map {
            guard let value = WeightDType(rawValue: $0) else { throw Usage("Use --dtype fp16 or fp32") }
            return value
        }
        let inferred = values["codec"].map { CodecResolver.implementation(in: URL(fileURLWithPath: $0)) }
        guard let decoder = AudioDecoder(rawValue: values["decoder"] ?? inferred?.rawValue ?? "standard"),
              let policy = BatchMode(rawValue: values["mode"] ?? "auto") else {
            throw Usage("Invalid decoder or mode")
        }
        flags = values
        mode = policy
        guard let idle = Int(values["idle-seconds"] ?? "0"),
              let limit = Int(values["queue-limit"] ?? "8") else {
            throw Usage("Expected --idle-seconds 0...86400 and --queue-limit 1...128")
        }
        let speakers = try values["speakers"].map {
            try JSONDecoder().decode([String: Speaker].self, from: Data(contentsOf: URL(fileURLWithPath: $0)))
        } ?? [:]
        let plans = values["plans"].map { URL(fileURLWithPath: $0, isDirectory: true) }
        output = values["output"].map { URL(fileURLWithPath: $0) }
            ?? CommandPaths.home.appending(path: "artifacts")
        let (codec, source) = CommandPaths.decoder(decoder, explicit: values["codec"])
        var engine = EngineOptions(
            model: root,
            codec: codec,
            decoder: decoder, adapters: adapters, references: references, embeddings: embeddings,
            referenceEncoder: values["encoder"].map { URL(fileURLWithPath: $0) }
                ?? (references.isEmpty ? nil : CommandPaths.assets.appending(path: "reference")),
            referenceCache: values["reference-cache"].map { URL(fileURLWithPath: $0) },
            referenceEncoderRevision: values["encoder-revision"] ?? (values["encoder"] == nil ? "v0.1.0" : "local"),
            tokenizer: values["tokenizer"].map { URL(fileURLWithPath: $0) }, dtype: dtype)
        engine.decoderSource = source
        if let raw = values["gpu-decode"] {
            guard let fraction = Double(raw), (0...1).contains(fraction),
                  decoder == .standard || fraction == 0 else {
                throw Usage("Use --gpu-decode 0...1 (e.g. 0.40 for 40%) with --decoder standard only")
            }
            engine.gpuDecodeFraction = fraction
        }
        if let raw = values["micro-batch"] {
            guard let limit = Int(raw), (1...8).contains(limit) else { throw Usage("Use --micro-batch 1...8") }
            engine.microBatchSize = limit
        }
        let base = try ServiceConfiguration(
            engine: engine, output: output, mode: policy, speakers: speakers, plans: plans,
            precision: "unknown",
            tokenizerRevision: values["tokenizer-revision"] ?? (values["tokenizer"] == nil ? nil : "local"),
            decoderRevision: values["decoder-revision"] ?? "local",
            idleSeconds: idle, queueLimit: limit)
        models = try ServiceModels(base: base, named: named, directory: directory,
                                   defaultID: defaultID, revisions: revisions)
    }
}
