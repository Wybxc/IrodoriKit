import Foundation
import MLX
import MLXNN

extension IrodoriTTSConfig {
    /// The upstream config is stored as JSON. Its encoder metadata is optional.
    static func fromMetadata(_ metadata: [String: String], sidecar: URL? = nil) throws -> Self {
        guard let raw = metadata["config_json"],
              var dit = try JSONSerialization.jsonObject(with: Data(raw.utf8)) as? [String: Any] else {
            throw IrodoriTTSError.generation("Expected config.json or Irodori safetensors metadata")
        }
        let version = dit["prefix_dim"] == nil ? 4 : 5
        if let declared = dit["model_version"], String(describing: declared) != String(version) {
            throw IrodoriTTSError.weights("Unsupported model_version. Expected Irodori v4 or v5 Small.")
        }
        if let encoder = metadata["text_encoder_config_json"] {
            dit["text_encoder_config"] = try JSONSerialization.jsonObject(with: Data(encoder.utf8))
        } else if dit["text_encoder_config"] == nil, let sidecar,
                  FileManager.default.isReadableFile(atPath: sidecar.path) {
            dit["text_encoder_config"] = try JSONSerialization.jsonObject(with: Data(contentsOf: sidecar))
        }
        guard dit["text_encoder_config"] is [String: Any] else {
            throw IrodoriTTSError.weights("Missing text_encoder_config_json. Put the matching text_encoder_config.json beside the checkpoint.")
        }
        var root = [String: Any]()
        for key in ["codec_id", "sample_rate", "audio_downsample_factor", "ref_max_seconds"] {
            root[key] = dit[key]
        }
        if let sampling = dit["sampling"] as? [String: Any] {
            for key in ["max_clip_frames", "min_frames", "max_prefix_frames"] { root[key] = sampling[key] }
        }
        root["sampler"] = dit["sampling"]
        root["model_version"] = version
        root["max_caption_length"] = dit["max_caption_len"]
        root["dit"] = dit
        root["max_text_length"] = dit["max_text_len"]
        root["max_voice_length"] = dit["max_voice_len"]
        root["max_style_length"] = dit["max_style_len"]
        return try JSONDecoder().decode(Self.self, from: JSONSerialization.data(withJSONObject: root))
    }
}

/// Owned exclusively by the sampler actor. No MLX arrays cross actor boundaries.
final class IrodoriTTSModel: Module {
    let config: IrodoriTTSConfig
    var sampleRate: Int { config.sampleRate }
    @ModuleInfo(key: "model") var model: IrodoriDiT
    let precision: String
    // Module.update mutates the destination MLXArray objects in place. Retain
    // the original checkpoint handles separately, outside the Module tree.
    private let adapters = AdapterState()

    private final class AdapterState {
        var originals: [String: MLXArray] = [:]
        var active: URL?
        var patched = Set<String>()
    }

    func select(_ directory: URL?) throws {
        guard directory != adapters.active else { return }
        let patch = try directory.map { try Adapter.load($0, base: adapters.originals) } ?? [:]
        var updates = patch
        for key in adapters.patched where patch[key] == nil {
            updates[key] = adapters.originals[key]
        }
        try Task.checkCancellation()
        try update(parameters: ModuleParameters.unflattened(updates), verify: [.noUnusedKeys, .shapeMismatch])
        adapters.active = directory
        adapters.patched = Set(patch.keys)
    }

    private init(config: IrodoriTTSConfig, precision: String) throws {
        self.config = config
        self.precision = precision
        let heads = config.generator == .pdd ? config.sampler.numSteps : 1
        self._model = ModuleInfo(wrappedValue: try IrodoriDiT(cfg: config.dit, outputHeads: heads))
    }

    /// Training wrappers may have been retained in a full export or a PEFT target.
    static func unwrapped(_ key: String) -> String {
        var path = key[...]
        while let prefix = ["model.", "module.", "_orig_mod."].first(where: { path.hasPrefix($0) }) {
            path = path.dropFirst(prefix.count)
        }
        return String(path)
    }

    static func moduleKey(_ key: String) -> String {
        var parts = unwrapped(key).split(separator: ".").map(String.init)
        if parts.first == "cond_module" || parts.first == "delta_cond_module",
           parts.count > 1, Int(parts[1]) != nil {
            parts.insert("layers", at: 1)
        }
        let path = parts.map { component -> String in
            switch component {
            case "wk_voice": return "wkCaption"
            case "wv_voice": return "wvCaption"
            case "attention_adaln": return "attentionAdaLN"
            case "mlp_adaln": return "mlpAdaLN"
            default:
                let words = component.split(separator: "_")
                guard let head = words.first else { return component }
                return String(head) + words.dropFirst().map {
                    $0.prefix(1).uppercased() + $0.dropFirst()
                }.joined()
            }
        }.joined(separator: ".")
        return "model." + path
    }

    static func configuration(for file: URL, metadata: [String: String]) throws -> IrodoriTTSConfig {
        guard metadata["irodori_quantization_json"] == nil else {
            throw IrodoriTTSError.weights("Quantized checkpoints are unsupported. Use a floating-point v4 or v5 Small export.")
        }
        let config: IrodoriTTSConfig
        if metadata["config_json"] != nil {
            // An upstream export is self-describing even beside an unrelated config.json.
            let encoder = file.deletingLastPathComponent().appending(path: "text_encoder_config.json")
            config = try IrodoriTTSConfig.fromMetadata(metadata, sidecar: encoder)
        } else {
            let sidecar = file.deletingLastPathComponent().appending(path: "config.json")
            guard FileManager.default.isReadableFile(atPath: sidecar.path) else {
                throw IrodoriTTSError.weights("Missing upstream metadata or config.json beside \(file.lastPathComponent)")
            }
            config = try JSONDecoder().decode(IrodoriTTSConfig.self, from: Data(contentsOf: sidecar))
        }
        guard metadata["model_version"].map({ $0 == String(config.family.rawValue) }) ?? true,
              config.dit.modelDim == 1280, config.dit.numLayers == 12 else {
            throw IrodoriTTSError.weights("Expected Irodori v4 or v5 Small")
        }
        return config
    }

    // DeNA PDD exports keep the original RF metadata. Each sampling step
    // owns a contiguous 32-channel slice of the final linear layer.
    static func resolveGenerator(_ config: inout IrodoriTTSConfig, input: [Int]?, output: [Int]?,
                                 bias: [Int]?, delta: [String: [Int]] = [:]) throws {
        let channels = config.codec.latentDimension
        guard input == [1280, channels], let output, output.count == 2, output[1] == 1280 else {
            throw IrodoriTTSError.weights("Expected v4 or v5 Small input and output projections")
        }
        if config.dit.flowParameterization == "meanflow" {
            guard output[0] == channels, bias == [channels], delta == [
                "model.deltaCondModule.layers.0.weight": [1280, 512],
                "model.deltaCondModule.layers.2.weight": [1280, 1280],
                "model.deltaCondModule.layers.4.weight": [3840, 1280],
            ] else { throw IrodoriTTSError.weights("Invalid MeanFlow interval conditioning or output projection") }
            config.generator = .meanflow
            config.sampler.numSteps = 4
            return
        }
        guard delta.isEmpty else { throw IrodoriTTSError.weights("Interval conditioning requires MeanFlow metadata") }
        switch output[0] {
        case channels:
            config.generator = .rf
        case 2 * channels, 4 * channels:
            guard bias == [output[0]] else {
                throw IrodoriTTSError.weights("PDD requires one matching output bias per channel")
            }
            config.generator = .pdd
            config.sampler.numSteps = output[0] / channels
        default:
            throw IrodoriTTSError.weights("Expected RF or a 2/4-step PDD projection")
        }
    }

    static func load(_ options: EngineOptions) throws -> IrodoriTTSModel {
        let file = options.checkpointFile
        let (raw, metadata) = try loadArraysAndMetadata(url: file)
        var config = try configuration(for: file, metadata: metadata)
        let target: DType? = options.dtype.map { $0 == .fp16 ? .float16 : .float32 }
        var mapped = [String: MLXArray]()
        for (name, weight) in raw {
            let key = moduleKey(name)
            let value: MLXArray
            if key == "model.durationPredictor.bracketCodes" {
                guard weight.dtype == .int8 else { throw IrodoriTTSError.weights("Expected Int8 for \(name)") }
                value = weight
            } else {
                guard [.float16, .float32, .bfloat16].contains(weight.dtype) else {
                    throw IrodoriTTSError.weights("Unsupported dtype for \(name). Use floating-point weights.")
                }
                guard target != nil || weight.dtype != .bfloat16 else {
                    throw IrodoriTTSError.weights("BF16 storage requires an explicit fp16 or fp32 runtime dtype")
                }
                value = target.map { weight.asType($0) } ?? weight
            }
            guard mapped.updateValue(value, forKey: key) == nil else {
                throw IrodoriTTSError.weights("Duplicate mapped key: \(name)")
            }
        }
        try resolveGenerator(&config, input: mapped["model.inProj.weight"]?.shape,
                             output: mapped["model.outProj.weight"]?.shape, bias: mapped["model.outProj.bias"]?.shape,
                             delta: mapped.filter { $0.key.hasPrefix("model.deltaCondModule.") }.mapValues(\.shape))
        let dtype = mapped["model.inProj.weight"]?.dtype
        let network = try IrodoriTTSModel(config: config,
                                        precision: dtype == .float16 ? "fp16" : "fp32")
        try network.update(parameters: ModuleParameters.unflattened(mapped), verify: .all)
        network.adapters.originals = mapped
        network.train(false)
        eval(network.parameters())
        return network
    }
}
