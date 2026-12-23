import Foundation
import MLX
import MLXNN
import Tokenizers

/// Owned exclusively by the sampler actor. No MLX arrays cross actor boundaries.
final class IrodoriTTSModel: Module {
    let config: IrodoriTTSConfig
    var sampleRate: Int { config.sampleRate }
    @ModuleInfo(key: "model") var model: IrodoriDiT
    let tokenizer: (any Tokenizers.Tokenizer)?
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

    private init(config: IrodoriTTSConfig, tokenizer: any Tokenizers.Tokenizer, precision: String) throws {
        self.config = config
        self.tokenizer = tokenizer
        self.precision = precision
        self._model = ModuleInfo(wrappedValue: try IrodoriDiT(cfg: config.dit))
    }

    static func moduleKey(_ key: String) -> String {
        var parts = key.split(separator: ".").map(String.init)
        if parts.first == "model" { parts.removeFirst() }
        if ["cond_module", "delta_cond_module"].contains(parts.first ?? ""),
           parts.count > 1, Int(parts[1]) != nil {
            parts.insert("layers", at: 1)
        }
        let path = parts.map { component -> String in
            switch component {
            case "wk_voice": return "wkCaption"
            case "wv_voice": return "wvCaption"
            case "duration_predictor": return "v5Duration"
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

    static func load(at directory: URL) async throws -> IrodoriTTSModel {
        let file = directory.appending(path: "model.safetensors")
        let configFile = directory.appending(path: "config.json")
        let folder = try irodoriSanitizedTokenizerCopy(of: directory.appending(path: "tokenizer"))
        let tokenizer = try await AutoTokenizer.from(modelFolder: folder)
        let (raw, metadata) = try loadArraysAndMetadata(url: file)
        let config = FileManager.default.fileExists(atPath: configFile.path)
            ? try JSONDecoder().decode(IrodoriTTSConfig.self, from: Data(contentsOf: configFile))
            : try IrodoriTTSConfig.fromV5Metadata(metadata)
        guard config.modelVersion == 5, config.dit.latentDim == 32,
              config.audioDownsampleFactor == 1920, config.dit.modelDim == 1280,
              config.dit.numLayers == 12, !config.dit.useMeanflow, config.sampler.numSteps == 40 else {
            throw IrodoriTTSError.weights("Expected Irodori v5 Small RF, 40 steps")
        }
        var mapped = [String: MLXArray]()
        for (name, weight) in raw {
            guard mapped.updateValue(weight, forKey: moduleKey(name)) == nil else {
                throw IrodoriTTSError.weights("Duplicate mapped key: \(name)")
            }
        }
        guard let dtype = mapped["model.inProj.weight"]?.dtype, dtype == .float32 || dtype == .float16 else {
            throw IrodoriTTSError.weights("Expected original FP32 or MLX FP16 weights")
        }
        let network = try IrodoriTTSModel(config: config, tokenizer: tokenizer,
                                        precision: dtype == .float16 ? "fp16" : "fp32")
        try network.update(parameters: ModuleParameters.unflattened(mapped), verify: .all)
        network.adapters.originals = mapped
        network.train(false)
        eval(network.parameters())
        return network
    }
}
