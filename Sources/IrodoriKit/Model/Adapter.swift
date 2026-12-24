import Foundation
import MLX
import MLXNN

/// Plain PEFT LoRA linear layers plus an optional full duration head.
/// Validate the complete patch before publishing any of it to the live module.
struct Adapter {
    struct Config: Decodable {
        let r: Int
        let lora_alpha: Float
        let peft_type: String
        let bias: String?
        let use_dora: Bool?
        let use_rslora: Bool?
        let fan_in_fan_out: Bool?
        let lora_bias: Bool?
        let rank_pattern: [String: Int]?
        let alpha_pattern: [String: Float]?
        let modules_to_save: [String]?

        func validate() throws {
            guard peft_type == "LORA", r > 0, lora_alpha.isFinite, lora_alpha > 0,
                  bias == nil || bias == "none", use_dora != true, use_rslora != true,
                  fan_in_fan_out != true, lora_bias != true,
                  rank_pattern?.isEmpty != false, alpha_pattern?.isEmpty != false,
                  (modules_to_save ?? []).allSatisfy({ IrodoriTTSModel.unwrapped($0) == "duration_predictor" }) else {
                throw IrodoriTTSError.weights("Expected plain PEFT LoRA with uniform rank and alpha")
            }
        }
    }

    static func load(_ directory: URL, base: [String: MLXArray]) throws -> [String: MLXArray] {
        let config = try JSONDecoder().decode(Config.self, from: Data(contentsOf: directory.appending(path: "adapter_config.json")))
        let weights = try loadArrays(url: directory.appending(path: "adapter_model.safetensors"))
        return try merge(weights, config: config, base: base)
    }

    /// PEFT save_pretrained strips the adapter name. A state-dict export can
    /// retain one named slot and the modules_to_save wrapper on the full head.
    private static func normalized(_ weights: [String: MLXArray]) throws -> [String: MLXArray] {
        var tensors = [String: MLXArray]()
        var slot: String?
        for (raw, tensor) in weights {
            let prefix = "base_model.model."
            let key = raw.hasPrefix(prefix) ? String(raw.dropFirst(prefix.count)) : raw
            var parts = IrodoriTTSModel.unwrapped(key).components(separatedBy: ".")
            var name: String?
            if parts.count >= 4, ["lora_A", "lora_B"].contains(parts[parts.count - 3]), parts.last == "weight" {
                name = parts.remove(at: parts.count - 2)
            } else if parts.count >= 4, parts[0] == "duration_predictor", parts[1] == "modules_to_save" {
                name = parts[2]
                parts.removeSubrange(1...2)
            }
            if let name {
                guard !name.isEmpty, slot == nil || slot == name else {
                    throw IrodoriTTSError.weights("Expected a single named PEFT adapter")
                }
                slot = name
            }
            guard tensors.updateValue(tensor, forKey: parts.joined(separator: ".")) == nil else {
                throw IrodoriTTSError.weights("Duplicate PEFT tensor: \(raw)")
            }
        }
        return tensors
    }

    static func merge(_ weights: [String: MLXArray], config: Config,
                      base: [String: MLXArray]) throws -> [String: MLXArray] {
        try config.validate()
        let weights = try normalized(weights)
        let suffix = ".lora_A.weight"
        let multiplier = config.lora_alpha / Float(config.r)
        let includeDuration = config.modules_to_save?.isEmpty == false
        var patch = [String: MLXArray]()
        var consumed = Set<String>()
        var pairs = 0
        for (name, a) in weights {
            let key: String
            let value: MLXArray
            if name.hasPrefix("duration_predictor."), includeDuration {
                key = IrodoriTTSModel.moduleKey(name)
                guard let w = base[key], a.shape == w.shape,
                      a.dtype == w.dtype || (w.dtype != .int8 && [.float32, .float16, .bfloat16].contains(a.dtype)) else {
                    throw IrodoriTTSError.weights("Bad duration tensor: \(name)")
                }
                value = a.asType(w.dtype)
            } else if name.hasSuffix(suffix) {
                let stem = String(name.dropLast(suffix.count))
                key = IrodoriTTSModel.moduleKey(stem + ".weight")
                let partner = stem + ".lora_B.weight"
                guard let w = base[key], w.ndim == 2, w.dtype == .float16 || w.dtype == .float32,
                      let b = weights[partner], a.shape == [config.r, w.dim(1)],
                      b.shape == [w.dim(0), config.r],
                      [a,b].allSatisfy({ [.float32, .float16, .bfloat16].contains($0.dtype) }) else {
                    throw IrodoriTTSError.weights("Unmatched LoRA pair or wrong shape: \(name)")
                }
                // Accumulate the low-rank delta in FP32, even on a converted model.
                value = (w.asType(.float32) + matmul(b.asType(.float32), a.asType(.float32)) * multiplier).asType(w.dtype)
                consumed.insert(partner)
                pairs += 1
            } else {
                continue
            }
            guard patch.updateValue(value, forKey: key) == nil else {
                throw IrodoriTTSError.weights("Duplicate target: \(key)")
            }
            consumed.insert(name)
        }
        guard pairs > 0, consumed.count == weights.count else {
            throw IrodoriTTSError.weights("Empty adapter, orphaned B matrix or unsupported PEFT tensor")
        }
        if includeDuration {
            let duration = base.keys.filter { $0.hasPrefix("model.durationPredictor.") }
            guard !duration.isEmpty, duration.allSatisfy({ patch[$0] != nil }) else {
                throw IrodoriTTSError.weights("Incomplete saved duration predictor")
            }
        }
        eval(Array(patch.values))
        return patch
    }
}
