import Foundation
import IrodoriKit

/// Match the reference FP32 path on GPUs that support TF32. Honor an
/// explicit environment setting and leave the host process of SDK users alone.
package func configureCommandPrecision() {
    setenv("MLX_ENABLE_TF32", "0", 0)
}

package struct Usage: Error, LocalizedError {
    package let errorDescription: String?
    package init(_ message: String) { errorDescription = message }
}

package struct Options: Sendable {
    package let engine: EngineOptions
    package let output: URL
    package let mode: BatchMode
    package let flags: [String: String]

    package static let help = """
    --models DIR           Root containing fp16/, fp32/, standard/, fast/ and reference/ as needed (default models)
    --precision fp16|fp32  Select weights (default fp16)
    --model DIR            Explicit local v5 Small folder instead of --models/precision
    --decoder standard|fast  Core ML 48 kHz (default) or 24 kHz
    --codec DIR            Explicit Core ML decoder folder
    --adapter NAME=DIR     Register a PEFT directory (repeatable)
    --reference NAME=FILE  Register a 48 kHz recording (repeatable)
    --mode auto|serial|pipeline  Default auto pipelines 2+ standard items, otherwise serial
    --output DIR           Parent of unique output directories (default artifacts)
    """

    package init(_ args: [String], extra: Set<String> = []) throws {
        let common: Set<String> = ["models", "precision", "model", "decoder", "codec", "output", "mode"]
        var values = [String: String]()
        var adapters = [String: URL]()
        var references = [String: URL]()
        var args = args.makeIterator()
        while let arg = args.next() {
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
        let root = URL(fileURLWithPath: values["models"] ?? "models")
        let precision = values["precision"] ?? "fp16"
        guard ["fp16", "fp32"].contains(precision),
              let decoder = AudioDecoder(rawValue: values["decoder"] ?? "standard"),
              let policy = BatchMode(rawValue: values["mode"] ?? "auto") else {
            throw Usage("Invalid precision, decoder or mode")
        }
        mode = policy
        flags = values
        output = URL(fileURLWithPath: values["output"] ?? "artifacts")
        engine = EngineOptions(
            model: values["model"].map { URL(fileURLWithPath: $0) } ?? root.appending(path: precision),
            codec: values["codec"].map { URL(fileURLWithPath: $0) } ?? root.appending(path: decoder.rawValue),
            decoder: decoder, adapters: adapters, references: references,
            referenceEncoder: references.isEmpty ? nil : root.appending(path: "reference"))
    }
}
