import MLX
import MLXNN

/// v4.1 uses two independently biased AdaRN projections and learned
/// substitutes for both absent conditions. Each token contributes frames.
final class IrodoriV4DurationBlock: Module {
    @ModuleInfo var norm: EchoRMSNorm
    @ModuleInfo var mlp: EchoMLP
    @ModuleInfo var modulation: Linear
    @ModuleInfo var captionModulation: Linear

    init(_ cfg: IrodoriDiTConfig) {
        let d = cfg.durationHiddenDim
        _norm = ModuleInfo(wrappedValue: EchoRMSNorm(dimensions: d, eps: cfg.normEps))
        _mlp = ModuleInfo(wrappedValue: EchoMLP(modelSize: d, intermediateSize: d))
        _modulation = ModuleInfo(wrappedValue: Linear(cfg.speakerDim, d * 3))
        _captionModulation = ModuleInfo(wrappedValue: Linear(cfg.captionDimResolved, d * 3))
    }

    func callAsFunction(_ x: MLXArray, speaker: MLXArray, caption: MLXArray) -> MLXArray {
        let mod = modulation(silu(speaker)) + captionModulation(silu(caption))
        let parts = mod.split(parts: 3, axis: -1)
        return x + tanh(parts[2]) * mlp(norm(x) * (1 + parts[1]) + parts[0])
    }
}

final class IrodoriV4Duration: Module {
    @ParameterInfo var nullSpeaker: MLXArray
    @ParameterInfo var nullCaption: MLXArray
    @ModuleInfo var tokenInputProj: Linear
    @ModuleInfo var tokenBlocks: [IrodoriV4DurationBlock]
    @ModuleInfo var tokenOutNorm: EchoRMSNorm
    @ModuleInfo var tokenOutProj: Linear

    init(_ cfg: IrodoriDiTConfig) {
        let d = cfg.durationHiddenDim
        _nullSpeaker = ParameterInfo(wrappedValue: MLXArray.zeros([cfg.speakerDim]))
        _nullCaption = ParameterInfo(wrappedValue: MLXArray.zeros([cfg.captionDimResolved]))
        _tokenInputProj = ModuleInfo(wrappedValue: Linear(cfg.textDim, d))
        _tokenBlocks = ModuleInfo(wrappedValue: (0..<cfg.durationLayers).map { _ in IrodoriV4DurationBlock(cfg) })
        _tokenOutNorm = ModuleInfo(wrappedValue: EchoRMSNorm(dimensions: d, eps: cfg.normEps))
        _tokenOutProj = ModuleInfo(wrappedValue: Linear(d, 1))
    }

    func frames(text: MLXArray, speaker: MLXArray?, caption: MLXArray?) -> Float {
        let spk = speaker?[0..., 0, 0...] ?? nullSpeaker.reshaped(1, -1)
        let cap = caption?.mean(axis: 1) ?? nullCaption.reshaped(1, -1)
        var h = tokenInputProj(text[0])
        for block in tokenBlocks { h = block(h, speaker: spk, caption: cap) }
        return softplus(tokenOutProj(tokenOutNorm(h)).asType(.float32)).sum().item(Float.self)
    }
}
