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

    package static func models(_ path: String?) -> URL {
        path.map { URL(fileURLWithPath: $0, isDirectory: true) } ?? home.appending(path: "models")
    }
}

package struct Options: Sendable {
    package let configuration: ServiceConfiguration
    package let flags: [String: String]
    package var engine: EngineOptions { configuration.engine }
    package var mode: BatchMode { configuration.mode }
    package var output: URL { configuration.output }
    package let hasRegistrations: Bool

    package static let help = """
    --models DIR           Model root (default models/ under the data directory)
    --precision fp16|fp32  Select the checkpoint subdirectory (default fp16)
    --model PATH           Override with a local v5 Small RF directory or .safetensors file
    --tokenizer DIR        Override the tokenizer/ directory
    --dtype fp16|fp32      Cast floating weights at load time (default preserves FP16 or FP32)
    --decoder standard|fast  Core ML 48 kHz (default) or 24 kHz
    --codec DIR            Explicit Core ML decoder folder
    --adapter NAME=DIR     Register a PEFT directory (repeatable)
    --reference NAME=FILE  Register a 48 kHz recording (repeatable)
    --encoder DIR          Reference encoder folder or local upstream snapshot
    --reference-cache DIR  Persist encoded reference features here (off by default)
    --encoder-revision ID  Label a custom reference encoder
    --speakers FILE        JSON object mapping speaker names to aliases and defaults
    --plans DIR            Allow relative .json and .jsonl plans under this directory
    --model-revision ID    Label a custom model revision in job snapshots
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

    package init(_ args: [String], extra: Set<String> = []) throws {
        let common: Set<String> = ["models", "precision", "model", "decoder", "codec", "output", "mode",
                                   "speakers", "plans", "model-revision", "decoder-revision", "tokenizer-revision",
                                   "reference-cache", "encoder-revision", "encoder", "tokenizer", "dtype"]
        var values = [String: String]()
        var adapters = [String: URL]()
        var references = [String: URL]()
        var args = args.makeIterator()
        while let arg = args.next() {
            if arg == "--play", extra.contains("play") {
                guard values.updateValue("true", forKey: "play") == nil else { throw Usage("Repeated --play") }
                continue
            }
            guard arg.hasPrefix("--"), let value = args.next(), !value.isEmpty else {
                throw Usage("Expected --option value for \(arg)")
            }
            let key = String(arg.dropFirst(2))
            if key == "adapter" || key == "reference" {
                let pair = value.split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false)
                guard pair.count == 2, !pair[0].isEmpty, !pair[1].isEmpty else { throw Usage("Use \(arg) NAME=PATH") }
                let name = String(pair[0])
                let file = URL(fileURLWithPath: String(pair[1]))
                let prior = key == "adapter" ? adapters.updateValue(file, forKey: name) : references.updateValue(file, forKey: name)
                if prior != nil { throw Usage("Duplicate \(arg) alias") }
            } else {
                guard common.contains(key) || extra.contains(key), values.updateValue(value, forKey: key) == nil else {
                    throw Usage("Unknown or repeated flag: \(arg)")
                }
            }
        }
        let root = CommandPaths.models(values["models"])
        let precision = values["precision"] ?? "fp16"
        let dtype = try values["dtype"].map {
            guard let value = WeightDType(rawValue: $0) else { throw Usage("Use --dtype fp16 or fp32") }
            return value
        }
        if let path = values["model"], ["pt", "pth", "bin"].contains(URL(fileURLWithPath: path).pathExtension) {
            throw Usage("Use an exported v5 Small RF .safetensors checkpoint with --model")
        }
        guard ["fp16", "fp32"].contains(precision),
              let decoder = AudioDecoder(rawValue: values["decoder"] ?? "standard"),
              let policy = BatchMode(rawValue: values["mode"] ?? "auto") else {
            throw Usage("Invalid precision, decoder or mode")
        }
        flags = values
        hasRegistrations = !adapters.isEmpty || !references.isEmpty
        guard let idle = Int(values["idle-seconds"] ?? "0"),
              let limit = Int(values["queue-limit"] ?? "8") else {
            throw Usage("Expected --idle-seconds 0...86400 and --queue-limit 1...128")
        }
        let pinned = precision == "fp16" ? "9979d5f4ee39f402815b32dd55e334a848c206bb"
                                        : "041d283300abd513046421c706165700e0b2c1dd"
        let revision = values["model-revision"] ?? (values["model"] == nil ? pinned : "local")
        let speakers = try values["speakers"].map {
            try JSONDecoder().decode([String: Speaker].self, from: Data(contentsOf: URL(fileURLWithPath: $0)))
        } ?? [:]
        let plans = values["plans"].map { URL(fileURLWithPath: $0, isDirectory: true) }
        let output = values["output"].map { URL(fileURLWithPath: $0) }
            ?? CommandPaths.home.appending(path: "artifacts")
        let engine = EngineOptions(
            model: values["model"].map { URL(fileURLWithPath: $0) } ?? root.appending(path: precision),
            codec: values["codec"].map { URL(fileURLWithPath: $0) } ?? root.appending(path: decoder.rawValue),
            decoder: decoder, adapters: adapters, references: references,
            referenceEncoder: values["encoder"].map { URL(fileURLWithPath: $0) }
                ?? (references.isEmpty ? nil : root.appending(path: "reference")),
            referenceCache: values["reference-cache"].map { URL(fileURLWithPath: $0) },
            referenceEncoderRevision: values["encoder-revision"] ?? (values["encoder"] == nil ? "v0.1.0" : "local"),
            tokenizer: values["tokenizer"].map { URL(fileURLWithPath: $0) }, dtype: dtype)
        configuration = try ServiceConfiguration(
            engine: engine, output: output, mode: policy, speakers: speakers, plans: plans,
            precision: values["model"] == nil ? precision : "unknown", modelRevision: revision,
            tokenizerRevision: values["tokenizer-revision"] ?? (values["tokenizer"] == nil ? nil : "local"),
            decoderRevision: values["decoder-revision"] ?? (values["codec"] == nil ? "v0.1.0" : "local"),
            idleSeconds: idle, queueLimit: limit)
    }
}
