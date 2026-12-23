import Foundation
import MLX
import MLXNN

/// v5 predicts one duration per closed [...] event and a rate per opening scope.
/// Indices refer to the unpadded tokens of one utterance.
struct IrodoriDurationLayout {
    var units: [Range<Int>] = []
    var silent: [Bool]
    var sources: [[Int]]

    init(ids: [Int], codes: [Int8], base: Int, tags: [String]) {
        silent = Array(repeating: false, count: ids.count)
        sources = Array(repeating: [], count: ids.count)
        // Bit flags in the checkpoint: opens, closes first, ends open, self-closed.
        var start: Int?
        for (i, code) in codes.enumerated() where code != 0 {
            if let first = start, code & 2 != 0 {
                units.append(first..<(code & 1 == 0 ? i + 1 : i))
            }
            start = code & 4 != 0 ? i : nil
            if code & 8 != 0 && start == nil { units.append(i..<(i + 1)) }
        }
        for unit in units {
            for i in unit { silent[i] = true }
        }
        for (offset, tag) in tags.enumerated() where tag.hasPrefix("<") && !tag.hasPrefix("</") {
            guard let close = tags.firstIndex(of: "</" + tag.dropFirst()) else { continue }
            var stack: [Int] = []
            for (i, id) in ids.enumerated() {
                if id == base + offset {
                    stack.append(i)
                    silent[i] = true
                } else if id == base + close {
                    _ = stack.popLast()
                    silent[i] = true
                } else if let open = stack.last {
                    sources[i].append(open)
                }
            }
        }
    }
}

final class IrodoriV5DurationBlock: Module {
    @ModuleInfo var norm: EchoRMSNorm
    @ModuleInfo var mlp: EchoMLP
    @ModuleInfo var modulation: Linear
    @ModuleInfo var voiceModulation: Linear
    @ModuleInfo var styleModulation: Linear

    init(_ cfg: IrodoriDiTConfig) {
        let d = cfg.durationHiddenDim
        _norm = ModuleInfo(wrappedValue: EchoRMSNorm(dimensions: d, eps: cfg.normEps))
        _mlp = ModuleInfo(wrappedValue: EchoMLP(modelSize: d, intermediateSize: d))
        _modulation = ModuleInfo(wrappedValue: Linear(cfg.speakerDim, d * 3))
        _voiceModulation = ModuleInfo(wrappedValue: Linear(cfg.captionDimResolved, d * 3, bias: false))
        _styleModulation = ModuleInfo(wrappedValue: Linear(cfg.captionDimResolved, d * 3, bias: false))
    }

    func callAsFunction(_ x: MLXArray, speaker: MLXArray, voice: MLXArray, style: MLXArray) -> MLXArray {
        let mod = modulation(silu(speaker)) + voiceModulation(silu(voice)) + styleModulation(silu(style))
        let parts = mod.split(parts: 3, axis: -1)
        return x + tanh(parts[2]) * mlp(norm(x) * (1 + parts[1]) + parts[0])
    }
}

final class IrodoriV5Duration: Module {
    let cfg: IrodoriDiTConfig
    @ParameterInfo var nullSpeaker: MLXArray
    @ParameterInfo var bracketCodes: MLXArray
    @ModuleInfo var tokenInputProj: Linear
    @ModuleInfo var tokenBlocks: [IrodoriV5DurationBlock]
    @ModuleInfo var tokenOutNorm: EchoRMSNorm
    @ModuleInfo var tokenOutProj: Linear
    @ModuleInfo var unitOutNorm: EchoRMSNorm
    @ModuleInfo var unitOutProj: Linear
    @ModuleInfo var scopeRateNorm: EchoRMSNorm
    @ModuleInfo var scopeRateOutProj: Linear

    init(_ cfg: IrodoriDiTConfig) {
        self.cfg = cfg
        let d = cfg.durationHiddenDim
        _nullSpeaker = ParameterInfo(wrappedValue: MLXArray.zeros([cfg.speakerDim]))
        _bracketCodes = ParameterInfo(wrappedValue: MLXArray.zeros([cfg.textVocabSize + cfg.textSpecialTokens.count], dtype: .int8))
        _tokenInputProj = ModuleInfo(wrappedValue: Linear(cfg.textDim, d))
        _tokenBlocks = ModuleInfo(wrappedValue: (0..<cfg.durationLayers).map { _ in IrodoriV5DurationBlock(cfg) })
        _tokenOutNorm = ModuleInfo(wrappedValue: EchoRMSNorm(dimensions: d, eps: cfg.normEps))
        _tokenOutProj = ModuleInfo(wrappedValue: Linear(d, 1))
        _unitOutNorm = ModuleInfo(wrappedValue: EchoRMSNorm(dimensions: d, eps: cfg.normEps))
        _unitOutProj = ModuleInfo(wrappedValue: Linear(d, 1))
        _scopeRateNorm = ModuleInfo(wrappedValue: EchoRMSNorm(dimensions: d, eps: cfg.normEps))
        _scopeRateOutProj = ModuleInfo(wrappedValue: Linear(d, 1))
    }

    func frames(ids: MLXArray, text: MLXArray, speaker: MLXArray?, voice: MLXArray?, style: MLXArray?) -> Float {
        let layout = IrodoriDurationLayout(
            ids: ids.asArray(Int32.self).map(Int.init), codes: bracketCodes[ids].asArray(Int8.self),
            base: cfg.textVocabSize, tags: cfg.textSpecialTokens)
        let empty = MLXArray.zeros([1, cfg.captionDimResolved])
        let spk = speaker?[0..., 0, 0...] ?? nullSpeaker.reshaped(1, -1)
        let v = voice?.mean(axis: 1) ?? empty
        let s = style?.mean(axis: 1) ?? empty
        var h = tokenInputProj(text[0])
        for block in tokenBlocks { h = block(h, speaker: spk, voice: v, style: s) }
        let token = softplus(tokenOutProj(tokenOutNorm(h)).asType(.float32))
        let rate = scopeRateOutProj(scopeRateNorm(h)).asType(.float32)
        eval(token, rate)
        let alpha = rate.asArray(Float.self)
        var total: Float = 0
        for (i, frames) in token.asArray(Float.self).enumerated() where !layout.silent[i] {
            let logRate = layout.sources[i].reduce(Float(0)) { $0 + alpha[$1] }
            total += frames * exp(min(3, max(-3, logRate)))
        }
        if !layout.units.isEmpty {
            let pooled = MLX.stacked(layout.units.map { h[$0].asType(.float32).mean(axis: 0) })
            total += softplus(unitOutProj(unitOutNorm(pooled)).asType(.float32)).sum().item(Float.self)
        }
        return total
    }
}

extension IrodoriTTSModel {
    /// The target and the history share the training window. Manual lengths
    /// can end between codec frames, so keep a separate sample count.
    func v5TargetLength(
        _ c: IrodoriV5Conditions, seconds: Float?, continuing: Bool
    ) throws -> (frames: Int, samples: Int) {
        let hop = config.audioDownsampleFactor
        let capacity = config.maxClipFrames - (continuing ? config.minFrames : 0)
        let s = config.sampler
        let maxSamples = Int(min(Float(capacity * hop), floor(s.maxSeconds * Float(sampleRate))))
        guard maxSamples > 0 else { throw IrodoriTTSError.generation("No room for the requested continuation") }
        let minSamples = min(s.minSeconds * Float(sampleRate), Float(maxSamples))
        if let seconds {
            guard seconds.isFinite, seconds > 0 else { throw IrodoriTTSError.generation("Invalid duration") }
            // Decimal durations such as 2.1 s can land just below a whole
            // sample in Float. Round the bounded target to the nearest sample.
            let requested = Double(seconds) * Double(sampleRate)
            let samples = max(1, Int(min(Double(maxSamples), max(Double(minSamples), requested)).rounded()))
            return ((samples + hop - 1) / hop, samples)
        }
        guard let predictor = model.v5Duration else {
            throw IrodoriTTSError.generation("Provide seconds for a checkpoint without a duration predictor")
        }
        let predicted = predictor.frames(
            ids: c.durationIDs, text: c.durationText, speaker: c.speaker, voice: c.voice, style: c.style)
            * s.durationScale
        guard predicted.isFinite else { throw IrodoriTTSError.generation("Non-finite duration") }
        let lower = max(1, Int(ceil(minSamples / Float(hop))))
        let upper = max(1, maxSamples / hop)
        let frames = max(lower, Int(min(Float(upper), max(0, predicted.rounded(.toNearestOrEven)))))
        return (frames, min(frames * hop, maxSamples))
    }
}
