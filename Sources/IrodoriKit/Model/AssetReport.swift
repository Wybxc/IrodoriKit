import Foundation

public enum GeneratorKind: String, Codable, Sendable {
    case rf, pdd, meanflow
}

/// Conditioning supported by a verified model family in this runtime.
/// Availability of a particular reference recording is checked separately.
public struct ModelCapabilities: Codable, Equatable, Sendable {
    public let supportsCaption: Bool
    public let supportsVoiceCaption: Bool
    public let supportsStyleCaption: Bool
    public let supportsReferenceAudio: Bool
    public let supportsContinuation: Bool

    private enum CodingKeys: String, CodingKey {
        case supportsCaption = "caption"
        case supportsVoiceCaption = "voice_caption"
        case supportsStyleCaption = "style_caption"
        case supportsReferenceAudio = "reference_audio"
        case supportsContinuation = "continuation"
    }

    static func small(family: ModelFamily, generator: GeneratorKind) -> Self {
        Self(supportsCaption: family == .v4, supportsVoiceCaption: family == .v5 && generator != .meanflow,
             supportsStyleCaption: family == .v5,
             supportsReferenceAudio: true, supportsContinuation: false)
    }

    package func validate(_ request: SpeechRequest) throws {
        if supportsCaption, request.voice != nil || request.style != nil {
            throw IrodoriTTSError.generation("Use caption instead of voice or style for v4 models.")
        }
        if !supportsCaption, request.caption != nil {
            throw IrodoriTTSError.generation("Use voice or style where supported instead of caption for v5 models.")
        }
        if !supportsVoiceCaption, let voice = request.voice, !voice.irodoriPythonStripped().isEmpty {
            throw IrodoriTTSError.generation("This model does not support Voice Design. Omit voice or use reference audio.")
        }
        if !supportsStyleCaption, let style = request.style, !style.irodoriPythonStripped().isEmpty {
            throw IrodoriTTSError.generation("This model does not support style captions.")
        }
        if !supportsReferenceAudio, request.reference != nil {
            throw IrodoriTTSError.generation("This model does not support reference audio.")
        }
    }
}

/// An explicit local inventory. No Core ML graphs or neural networks are instantiated.
public struct AssetReport: Codable, Sendable {
    public let missing: [String]
    /// Storage precision of the input projection, independent of the runtime dtype.
    public let precision: String?
    public let configuration: String?
    public let issue: String?
    /// The generator family validated by the checkpoint loader, independent of revision labels.
    public internal(set) var modelVersion: String?

    public internal(set) var capabilities: ModelCapabilities?
    public internal(set) var generator: GeneratorKind?
    public internal(set) var samplingSteps: Int?

    private enum CodingKeys: String, CodingKey {
        case missing, precision, configuration, issue, capabilities, generator
        case samplingSteps = "sampling_steps"
        case modelVersion = "model_version"
    }
}

extension EngineOptions {
    package var checkpointFile: URL {
        model.pathExtension == "safetensors" ? model : model.appending(path: "model.safetensors")
    }

    package var tokenizerDirectory: URL {
        if let tokenizer { return tokenizer }
        let folder = checkpointFile.deletingLastPathComponent()
        let local = folder.appending(path: "tokenizer")
        // Upstream exports can share a tokenizer one level above a checkpoint.
        if FileManager.default.fileExists(atPath: local.appending(path: "tokenizer_config.json").path) { return local }
        let shared = folder.deletingLastPathComponent().appending(path: "tokenizer")
        return FileManager.default.fileExists(atPath: shared.appending(path: "tokenizer_config.json").path)
            ? shared : local
    }

    public func inspect() -> AssetReport {
        inspect(using: inspectCheckpoint())
    }

    /// The catalog can reuse the checkpoint header without walking the
    /// service's decoder, tokenizer or voice assets for each listed model.
    package func inspect(using checkpoint: AssetReport) -> AssetReport {
        let tokens = tokenizerDirectory
        var missing = checkpoint.missing
        for file in ["tokenizer.json", "tokenizer_config.json"] {
            if !FileManager.default.isReadableFile(atPath: tokens.appending(path: file).path) {
                missing.append("model/tokenizer/" + file)
            }
        }
        missing += CodecAssets(decoder).missing(in: codec)
        if !references.isEmpty || referenceEncoder != nil {
            if let referenceEncoder { missing += CodecAssets.reference.missing(in: referenceEncoder) }
            else { missing.append("reference/dacvae_encode_stats.mlmodelc") }
        }
        for (name, url) in references.sorted(by: { $0.key < $1.key }) {
            if !FileManager.default.isReadableFile(atPath: url.path) { missing.append("recording/" + name) }
        }
        for (name, folder) in adapters.sorted(by: { $0.key < $1.key }) {
            for file in ["adapter_config.json", "adapter_model.safetensors"] {
                if !FileManager.default.isReadableFile(atPath: folder.appending(path: file).path) {
                    missing.append("adapter/" + name + "/" + file)
                }
            }
        }
        return AssetReport(missing: missing, precision: checkpoint.precision, configuration: checkpoint.configuration,
                           issue: checkpoint.issue, modelVersion: checkpoint.modelVersion,
                           capabilities: checkpoint.capabilities, generator: checkpoint.generator, samplingSteps: checkpoint.samplingSteps)
    }

    package func inspectCheckpoint() -> AssetReport {
        let weights = checkpointFile
        guard FileManager.default.isReadableFile(atPath: weights.path) else {
            return AssetReport(missing: ["model/" + weights.lastPathComponent],
                               precision: nil, configuration: nil, issue: nil)
        }
        do {
            let (precision, source, config) = try header(of: weights)
            let warning = precision == "bf16" && dtype == nil
                ? "BF16 storage requires an explicit fp16 or fp32 runtime dtype" : nil
            return AssetReport(missing: [], precision: precision, configuration: source,
                               issue: warning, modelVersion: config.modelVersion.map(String.init),
                               capabilities: config.capabilities, generator: config.generator, samplingSteps: config.sampler.numSteps)
        } catch {
            return AssetReport(missing: [], precision: nil, configuration: nil, issue: error.localizedDescription)
        }
    }

    private func header(of url: URL) throws -> (String, String, IrodoriTTSConfig) {
        guard try url.resolvingSymlinksInPath().resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else {
            throw IrodoriTTSError.weights("Expected a regular safetensors file")
        }
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        guard let prefix = try file.read(upToCount: 8), prefix.count == 8 else {
            throw IrodoriTTSError.weights("Missing safetensors header")
        }
        let length = prefix.withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)) }
        guard length > 0, length <= 8 * 1024 * 1024,
              let data = try file.read(upToCount: Int(length)), data.count == length,
              let header = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw IrodoriTTSError.weights("Invalid safetensors header")
        }
        let metadata = header["__metadata__"] as? [String: String] ?? [:]
        var config = try IrodoriTTSModel.configuration(for: url, metadata: metadata)
        var input, output, bias: [String: Any]?
        var delta: [String: [Int]] = [:]
        for (key, value) in header where key.hasSuffix("_proj.weight") || key.hasSuffix("out_proj.bias")
            || key.contains("delta_cond_module.") {
            switch IrodoriTTSModel.unwrapped(key) {
            case "out_proj.bias": bias = value as? [String: Any]
            case "in_proj.weight": input = value as? [String: Any]
            case "out_proj.weight": output = value as? [String: Any]
            case let name where name.hasPrefix("delta_cond_module."):
                delta[IrodoriTTSModel.moduleKey(name)] = (value as? [String: Any])?["shape"] as? [Int] ?? []
            default: break
            }
        }
        try IrodoriTTSModel.resolveGenerator(&config, input: input?["shape"] as? [Int],
                                             output: output?["shape"] as? [Int], bias: bias?["shape"] as? [Int],
                                             delta: delta)
        guard let dtype = input?["dtype"] as? String,
              let precision = ["F16": "fp16", "F32": "fp32", "BF16": "bf16"][dtype] else {
            throw IrodoriTTSError.weights("Expected a floating-point v4 or v5 Small input projection")
        }
        return (precision, metadata["config_json"] == nil ? "config.json" : "safetensors", config)
    }
}
