import Foundation
import MLX
import MLXNN

// MARK: - Irodori DiT (MLX Swift port of mlx_audio/tts/models/irodori_tts/model.py)
//
// Reuses Echo TTS primitives where the math and weight keys are identical:
//   EchoRMSNorm == RMSNorm, EchoLowRankAdaLN == LowRankAdaLN, EchoMLP == SwiGLU,
//   EchoSelfAttention == SelfAttention (non-causal), EchoEncoderTransformerBlock == TextBlock,
//   echoTtsPrecomputeFreqsCis / echoTtsApplyRotaryEmb / echoTtsTimestepEmbedding.

private let fusedResidual: @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray =
    compile(shapeless: true) { x, gate, value in x + gate * value }

private let fusedAttentionGate: @Sendable (MLXArray, MLXArray) -> MLXArray =
    compile(shapeless: true) { x, gate in x * sigmoid(gate) }

typealias IrodoriKVCache = (keys: MLXArray, values: MLXArray)

// MARK: - Helpers

/// A query-independent additive mask shared by every layer and timestep
/// with the same classifier-free guidance branches.
func irodoriAttentionMask(_ contexts: MLXArray, frames: Int, dtype: DType, lengths: [Int]? = nil) -> MLXArray {
    let framesMask = lengths.map {
        MLX.arange(frames) .< MLXArray($0.map(Int32.init)).reshaped(-1, 1)
    } ?? MLXArray.ones([contexts.dim(0), frames], dtype: .bool)
    let valid = concatenated([framesMask, contexts], axis: 1)
    let bias = MLX.where(valid, MLXArray(Float.zero), MLXArray(-Float.infinity))
    return bias.asType(dtype).expandedDimensions(axes: [1, 2])
}

// MARK: - Joint attention

/// Joint attention over latent self-tokens, text context, and speaker/caption context.
/// Half-RoPE: RoPE applied to the first half of attention heads.
final class IrodoriJointAttention: Module {
    let numHeads: Int
    let headDim: Int
    let scale: Float
    let hasSpeakerCondition: Bool
    let hasCaptionCondition: Bool

    @ModuleInfo(key: "wq") var wq: Linear
    @ModuleInfo(key: "wk") var wk: Linear
    @ModuleInfo(key: "wv") var wv: Linear
    @ModuleInfo(key: "wk_text") var wkText: Linear
    @ModuleInfo(key: "wv_text") var wvText: Linear
    @ModuleInfo(key: "wk_speaker") var wkSpeaker: Linear?
    @ModuleInfo(key: "wv_speaker") var wvSpeaker: Linear?
    @ModuleInfo var wkStyle: Linear?
    @ModuleInfo var wvStyle: Linear?
    @ModuleInfo var wkLatent: Linear?
    @ModuleInfo var wvLatent: Linear?
    @ModuleInfo(key: "wk_caption") var wkCaption: Linear?
    @ModuleInfo(key: "wv_caption") var wvCaption: Linear?
    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "wo") var wo: Linear
    @ModuleInfo(key: "q_norm") var qNorm: EchoRMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: EchoRMSNorm

    init(
        dim: Int,
        heads: Int,
        textCtxDim: Int,
        speakerCtxDim: Int?,
        normEps: Float,
        captionCtxDim: Int?,
        prefixDim: Int? = nil
    ) throws {
        precondition(dim % heads == 0, "dim must be divisible by heads")
        guard speakerCtxDim != nil || captionCtxDim != nil else {
            throw IrodoriTTSError.generation(
                "At least one of speakerCtxDim or captionCtxDim must be set"
            )
        }
        self.numHeads = heads
        self.headDim = dim / heads
        self.scale = 1 / sqrt(Float(self.headDim))
        self.hasSpeakerCondition = speakerCtxDim != nil
        self.hasCaptionCondition = captionCtxDim != nil

        self._wq = ModuleInfo(wrappedValue: Linear(dim, dim, bias: false))
        self._wk = ModuleInfo(wrappedValue: Linear(dim, dim, bias: false))
        self._wv = ModuleInfo(wrappedValue: Linear(dim, dim, bias: false))
        self._wkText = ModuleInfo(wrappedValue: Linear(textCtxDim, dim, bias: false))
        self._wvText = ModuleInfo(wrappedValue: Linear(textCtxDim, dim, bias: false))
        self._wkSpeaker = ModuleInfo(wrappedValue: speakerCtxDim.map { Linear($0, dim, bias: false) })
        self._wvSpeaker = ModuleInfo(wrappedValue: speakerCtxDim.map { Linear($0, dim, bias: false) })
        let styleDim = prefixDim == nil ? nil : captionCtxDim
        self._wkStyle = ModuleInfo(wrappedValue: styleDim.map { Linear($0, dim, bias: false) })
        self._wvStyle = ModuleInfo(wrappedValue: styleDim.map { Linear($0, dim, bias: false) })
        self._wkLatent = ModuleInfo(wrappedValue: prefixDim.map { Linear($0, dim, bias: false) })
        self._wvLatent = ModuleInfo(wrappedValue: prefixDim.map { Linear($0, dim, bias: false) })
        self._wkCaption = ModuleInfo(wrappedValue: captionCtxDim.map { Linear($0, dim, bias: false) })
        self._wvCaption = ModuleInfo(wrappedValue: captionCtxDim.map { Linear($0, dim, bias: false) })
        self._gate = ModuleInfo(wrappedValue: Linear(dim, dim, bias: false))
        self._wo = ModuleInfo(wrappedValue: Linear(dim, dim, bias: false))
        self._qNorm = ModuleInfo(wrappedValue: EchoRMSNorm(shape: [heads, self.headDim], eps: normEps))
        self._kNorm = ModuleInfo(wrappedValue: EchoRMSNorm(shape: [heads, self.headDim], eps: normEps))
    }

    /// Apply RoPE to the first half of attention heads only.
    func applyRotaryHalf(_ y: MLXArray, freqsCis: EchoTTSRotaryCache) -> MLXArray {
        let half = y.shape[2] / 2
        let rotated = echoTtsApplyRotaryEmb(y[0..., 0..., 0..<half, 0...], freqsCis: freqsCis)
        // Compute the rotation in FP32, then restore the Q/K projection dtype.
        return MLX.concatenated([rotated.asType(y.dtype), y[0..., 0..., half..., 0...]], axis: 2)
    }

    func getKVCacheText(_ textState: MLXArray) -> IrodoriKVCache {
        let bsz = textState.shape[0]
        let length = textState.shape[1]
        let keys = kNorm(wkText(textState).reshaped([bsz, length, numHeads, headDim]))
        let values = wvText(textState).reshaped([bsz, length, numHeads, headDim])
        return (keys, values)
    }

    func getKVCacheSpeaker(_ speakerState: MLXArray) throws -> IrodoriKVCache {
        guard let wkSpeaker, let wvSpeaker else {
            throw IrodoriTTSError.generation("Speaker condition modules are missing")
        }
        let bsz = speakerState.shape[0]
        let length = speakerState.shape[1]
        let keys = kNorm(wkSpeaker(speakerState).reshaped([bsz, length, numHeads, headDim]))
        let values = wvSpeaker(speakerState).reshaped([bsz, length, numHeads, headDim])
        return (keys, values)
    }

    func getKVCacheCaption(_ captionState: MLXArray) throws -> IrodoriKVCache {
        guard let wkCaption, let wvCaption else {
            throw IrodoriTTSError.generation("Caption condition modules are missing")
        }
        let bsz = captionState.shape[0]
        let length = captionState.shape[1]
        let keys = kNorm(wkCaption(captionState).reshaped([bsz, length, numHeads, headDim]))
        let values = wvCaption(captionState).reshaped([bsz, length, numHeads, headDim])
        return (keys, values)
    }

    func callAsFunction(
        _ x: MLXArray,
        attentionMask: MLXArray,
        freqsCis: EchoTTSRotaryCache,
        kvCacheText: IrodoriKVCache
    ) -> MLXArray {
        let bsz = x.shape[0]
        let seqLen = x.shape[1]

        var q = wq(x).reshaped([bsz, seqLen, numHeads, headDim])
        var kSelf = wk(x).reshaped([bsz, seqLen, numHeads, headDim])
        let vSelf = wv(x).reshaped([bsz, seqLen, numHeads, headDim])
        let gateValues = gate(x)

        q = qNorm(q)
        kSelf = kNorm(kSelf)

        q = applyRotaryHalf(q, freqsCis: freqsCis)
        kSelf = applyRotaryHalf(kSelf, freqsCis: freqsCis)

        let keys = MLX.concatenated([kSelf, kvCacheText.keys], axis: 1)
        let values = MLX.concatenated([vSelf, kvCacheText.values], axis: 1)
        let output = MLXFast.scaledDotProductAttention(
            queries: q.transposed(0, 2, 1, 3),
            keys: keys.transposed(0, 2, 1, 3),
            values: values.transposed(0, 2, 1, 3),
            scale: scale,
            mask: attentionMask
        )
        let merged = output.transposed(0, 2, 1, 3).reshaped([bsz, seqLen, numHeads * headDim])
        return wo(fusedAttentionGate(merged, gateValues))
    }
}

// MARK: - Encoders
/// Retain the checkpoint’s backbone key layout for both ModernBERT encoders.
final class IrodoriPretrainedTextBackbone: Module {
    let hiddenSize: Int

    @ModuleInfo(key: "backbone") var backbone: IrodoriModernBertEncoder

    init(config: IrodoriModernBertConfig) throws {
        self.hiddenSize = config.hiddenSize
        self._backbone = ModuleInfo(wrappedValue: try IrodoriModernBertEncoder(config: config))
    }

    func callAsFunction(_ inputIDs: MLXArray, mask: MLXArray?) -> MLXArray {
        let state = backbone(inputIDs, mask: mask)
        guard let mask else { return state }
        return state * mask.expandedDimensions(axis: -1).asType(state.dtype)
    }
}

/// V5 projects each condition with a residual MLP.
final class IrodoriPretrainedConditionProjector: Module {
    @ModuleInfo(key: "projector") var projector: Linear
    @ModuleInfo(key: "residual_norm") var residualNorm: EchoRMSNorm
    @ModuleInfo(key: "residual_up") var residualUp: Linear
    @ModuleInfo(key: "residual_down") var residualDown: Linear

    init(backboneDim: Int, outputDim: Int, hiddenRatio: Float, normEps: Float) {
        self._projector = ModuleInfo(wrappedValue: Linear(backboneDim, outputDim, bias: true))
        let hiddenDim = max(1, Int((Float(outputDim) * hiddenRatio).rounded()))
        self._residualNorm = ModuleInfo(wrappedValue: EchoRMSNorm(dimensions: backboneDim, eps: normEps))
        self._residualUp = ModuleInfo(wrappedValue: Linear(backboneDim, hiddenDim, bias: true))
        self._residualDown = ModuleInfo(wrappedValue: Linear(hiddenDim, outputDim, bias: true))
    }

    func callAsFunction(_ state: MLXArray, mask: MLXArray?) -> MLXArray {
        let projected = projector(state) + residualDown(silu(residualUp(residualNorm(state))))
        guard let mask else { return projected }
        return projected * mask.expandedDimensions(axis: -1).asType(projected.dtype)
    }
}

/// Encoder for reference (speaker) audio latents.
/// Receives already-patched DACVAE latents: (B, S, latentDim * speakerPatchSize).
/// Uses non-causal attention (unlike Echo TTS which uses causal).
final class IrodoriReferenceLatentEncoder: Module {
    let headDim: Int

    @ModuleInfo(key: "in_proj") var inProj: Linear
    @ModuleInfo(key: "blocks") var blocks: [EchoEncoderTransformerBlock]

    init(
        inDim: Int,
        dim: Int,
        heads: Int,
        numLayers: Int,
        mlpRatio: Float,
        normEps: Float
    ) {
        self.headDim = dim / heads
        self._inProj = ModuleInfo(wrappedValue: Linear(inDim, dim, bias: true))
        let mlpHidden = Int(Float(dim) * mlpRatio)
        self._blocks = ModuleInfo(wrappedValue: (0 ..< numLayers).map { _ in
            EchoEncoderTransformerBlock(
                modelSize: dim,
                numHeads: heads,
                intermediateSize: mlpHidden,
                isCausal: false,
                normEps: normEps
            )
        })
    }

    func callAsFunction(_ latent: MLXArray, mask: MLXArray?) -> MLXArray {
        var x = inProj(latent) / 6
        let freqs = echoTtsPrecomputeFreqsCis(dim: headDim, end: x.shape[1])
        if let mask {
            let maskF = mask.expandedDimensions(axis: -1).asType(x.dtype)
            x = x * maskF
            for block in blocks {
                x = block(x, mask: mask, freqsCis: freqs)
                x = x * maskF
            }
            return x * maskF
        } else {
            for block in blocks {
                x = block(x, mask: nil, freqsCis: freqs)
            }
            return x
        }
    }
}

// MARK: - Diffusion block

/// Single DiT block: JointAttention + SwiGLU, both conditioned via LowRankAdaLN.
final class IrodoriDiffusionBlock: Module {
    @ModuleInfo(key: "attention") var attention: IrodoriJointAttention
    @ModuleInfo(key: "mlp") var mlp: EchoMLP
    @ModuleInfo(key: "attention_adaln") var attentionAdaLN: EchoLowRankAdaLN
    @ModuleInfo(key: "mlp_adaln") var mlpAdaLN: EchoLowRankAdaLN

    init(
        dim: Int,
        heads: Int,
        mlpHiddenDim: Int,
        textCtxDim: Int,
        speakerCtxDim: Int?,
        adalnRank: Int,
        normEps: Float,
        captionCtxDim: Int?,
        prefixDim: Int? = nil
    ) throws {
        self._attention = ModuleInfo(wrappedValue: try IrodoriJointAttention(
            dim: dim,
            heads: heads,
            textCtxDim: textCtxDim,
            speakerCtxDim: speakerCtxDim,
            normEps: normEps,
            captionCtxDim: captionCtxDim,
            prefixDim: prefixDim
        ))
        self._mlp = ModuleInfo(wrappedValue: EchoMLP(modelSize: dim, intermediateSize: mlpHiddenDim))
        self._attentionAdaLN = ModuleInfo(wrappedValue: EchoLowRankAdaLN(modelSize: dim, rank: adalnRank, eps: normEps))
        self._mlpAdaLN = ModuleInfo(wrappedValue: EchoLowRankAdaLN(modelSize: dim, rank: adalnRank, eps: normEps))
    }

    struct Modulation {
        let attention, mlp: EchoLowRankAdaLN.Modulation
    }

    func callAsFunction(
        _ x: MLXArray,
        modulation: Modulation, step: Int,
        attentionMask: MLXArray,
        freqsCis: EchoTTSRotaryCache,
        kvCacheText: IrodoriKVCache
    ) -> MLXArray {
        let (attentionInput, attentionGate) = attentionAdaLN(x, modulation.attention, step: step)
        let attended = attention(
            attentionInput,
            attentionMask: attentionMask,
            freqsCis: freqsCis,
            kvCacheText: kvCacheText
        )
        let withAttention = fusedResidual(x, attentionGate, attended)

        let (mlpInput, mlpGate) = mlpAdaLN(withAttention, modulation.mlp, step: step)
        return fusedResidual(withAttention, mlpGate, mlp(mlpInput))
    }
}

// MARK: - Main DiT model

/// Irodori-TTS DiT model (Swift port of TextToLatentRFDiT).
///
/// Input x_t : (B, S, latentDim * latentPatchSize); output v_t : same shape
/// (velocity prediction for the Rectified Flow ODE).
final class IrodoriDiT: Module {
    let cfg: IrodoriDiTConfig
    let headDim: Int

    /// v4 shares the transcript backbone with captions. Only v5 has a second backbone.
    @ModuleInfo(key: "pretrained_text_backbone") var pretrainedTextBackbone: IrodoriPretrainedTextBackbone
    @ModuleInfo(key: "text_encoder") var textEncoder: IrodoriPretrainedConditionProjector
    @ModuleInfo(key: "text_norm") var textNorm: EchoRMSNorm
    @ModuleInfo(key: "speaker_encoder") var speakerEncoder: IrodoriReferenceLatentEncoder
    @ModuleInfo(key: "speaker_norm") var speakerNorm: EchoRMSNorm
    @ModuleInfo(key: "caption_encoder") var captionEncoder: IrodoriPretrainedConditionProjector
    @ModuleInfo(key: "caption_norm") var captionNorm: EchoRMSNorm
    @ModuleInfo var pretrainedCaptionBackbone: IrodoriPretrainedTextBackbone?
    @ModuleInfo var styleEncoder: IrodoriPretrainedConditionProjector?
    @ModuleInfo var styleNorm: EchoRMSNorm?
    @ModuleInfo var prefixEncoder: IrodoriReferenceLatentEncoder?
    @ModuleInfo var prefixNorm: EchoRMSNorm?
    @ModuleInfo var durationPredictor: Module?
    @ModuleInfo(key: "cond_module") var condModule: EchoSequential
    @ModuleInfo(key: "delta_cond_module") var deltaCondModule: EchoSequential?
    @ModuleInfo(key: "in_proj") var inProj: Linear
    @ModuleInfo(key: "blocks") var blocks: [IrodoriDiffusionBlock]
    @ModuleInfo(key: "out_norm") var outNorm: EchoRMSNorm
    @ModuleInfo(key: "out_proj") var outProj: Linear

    init(cfg: IrodoriDiTConfig, outputHeads: Int) throws {
        self.cfg = cfg
        self.headDim = cfg.modelDim / cfg.numHeads

        guard let encoder = cfg.textEncoderConfig else {
            throw IrodoriTTSError.weights("Missing text encoder configuration")
        }
        func projector(_ dim: Int) -> IrodoriPretrainedConditionProjector {
            IrodoriPretrainedConditionProjector(
                backboneDim: encoder.hiddenSize, outputDim: dim,
                hiddenRatio: cfg.pretrainedProjectorHiddenRatio, normEps: cfg.normEps)
        }
        _pretrainedTextBackbone = ModuleInfo(wrappedValue: try IrodoriPretrainedTextBackbone(config: encoder))
        _textEncoder = ModuleInfo(wrappedValue: projector(cfg.textDim))
        _textNorm = ModuleInfo(wrappedValue: EchoRMSNorm(dimensions: cfg.textDim, eps: cfg.normEps))
        let speakerCtxDim = cfg.speakerDim
        let captionCtxDim = cfg.captionDimResolved
        _speakerEncoder = ModuleInfo(wrappedValue: IrodoriReferenceLatentEncoder(
            inDim: cfg.speakerPatchedLatentDim, dim: cfg.speakerDim, heads: cfg.speakerHeads,
            numLayers: cfg.speakerLayers, mlpRatio: cfg.speakerMlpRatioResolved, normEps: cfg.normEps))
        _speakerNorm = ModuleInfo(wrappedValue: EchoRMSNorm(dimensions: cfg.speakerDim, eps: cfg.normEps))
        _captionEncoder = ModuleInfo(wrappedValue: projector(cfg.captionDimResolved))
        _captionNorm = ModuleInfo(wrappedValue: EchoRMSNorm(dimensions: cfg.captionDimResolved, eps: cfg.normEps))
        if let width = cfg.prefixDim {
            _pretrainedCaptionBackbone = ModuleInfo(wrappedValue: try IrodoriPretrainedTextBackbone(config: encoder))
            _styleEncoder = ModuleInfo(wrappedValue: projector(cfg.captionDimResolved))
            _styleNorm = ModuleInfo(wrappedValue: EchoRMSNorm(dimensions: cfg.captionDimResolved, eps: cfg.normEps))
            _prefixEncoder = ModuleInfo(wrappedValue: IrodoriReferenceLatentEncoder(
                inDim: cfg.latentDim * cfg.prefixPatchSize, dim: width, heads: cfg.prefixHeads,
                numLayers: cfg.prefixLayers, mlpRatio: cfg.prefixMlpRatio, normEps: cfg.normEps))
            _prefixNorm = ModuleInfo(wrappedValue: EchoRMSNorm(dimensions: width, eps: cfg.normEps))
            _durationPredictor = ModuleInfo(wrappedValue: cfg.useDurationPredictor ? IrodoriV5Duration(cfg) : nil)
        } else {
            _durationPredictor = ModuleInfo(wrappedValue: cfg.useDurationPredictor ? IrodoriV4Duration(cfg) : nil)
        }


        func timeProjection() -> EchoSequential {
            EchoSequential([
                Linear(cfg.timestepEmbedDim, cfg.modelDim, bias: false),
                SiLU(),
                Linear(cfg.modelDim, cfg.modelDim, bias: false),
                SiLU(),
                Linear(cfg.modelDim, cfg.modelDim * 3, bias: false),
            ])
        }
        _condModule = ModuleInfo(wrappedValue: timeProjection())
        _deltaCondModule = ModuleInfo(wrappedValue: cfg.flowParameterization == "meanflow" ? timeProjection() : nil)
        self._inProj = ModuleInfo(wrappedValue: Linear(cfg.patchedLatentDim, cfg.modelDim, bias: true))
        let mlpHidden = Int(Float(cfg.modelDim) * cfg.mlpRatio)
        self._blocks = ModuleInfo(wrappedValue: try (0 ..< cfg.numLayers).map { _ in
            try IrodoriDiffusionBlock(
                dim: cfg.modelDim,
                heads: cfg.numHeads,
                mlpHiddenDim: mlpHidden,
                textCtxDim: cfg.textDim,
                speakerCtxDim: speakerCtxDim,
                adalnRank: cfg.adalnRank,
                normEps: cfg.normEps,
                captionCtxDim: captionCtxDim,
                prefixDim: cfg.prefixDim
            )
        })
        self._outNorm = ModuleInfo(wrappedValue: EchoRMSNorm(dimensions: cfg.modelDim, eps: cfg.normEps))
        self._outProj = ModuleInfo(wrappedValue: Linear(cfg.modelDim, cfg.patchedLatentDim * outputHeads, bias: true))
    }

    static func timeCondition(_ times: MLXArray, interval: Float?, size: Int, dtype: DType,
                              time: EchoSequential, delta: EchoSequential?) -> MLXArray {
        let t = echoTtsTimestepEmbedding(times, embedSize: size)
        let condition = time(t.asType(dtype))
        guard let interval, let delta else { return condition }
        let embedding = echoTtsTimestepEmbedding(MLXArray([interval]), embedSize: size)
        return condition + delta(embedding.asType(dtype))
    }

    /// Timestep conditioning is independent of the evolving latent. Batch
    /// these small projections once for the current adapter and schedule.
    func modulation(_ times: MLXArray, interval: Float? = nil) -> [IrodoriDiffusionBlock.Modulation] {
        let condition = Self.timeCondition(times, interval: interval, size: cfg.timestepEmbedDim,
                                           dtype: inProj.weight.dtype, time: condModule, delta: deltaCondModule)
        let parts = condition.split(parts: 3, axis: -1)
        return blocks.map {
            .init(attention: $0.attentionAdaLN.modulation(parts), mlp: $0.mlpAdaLN.modulation(parts))
        }
    }

    func forwardWithConditions(
        xT: MLXArray, step: Int, modulation: [IrodoriDiffusionBlock.Modulation],
        freqs: EchoTTSRotaryCache, mask: MLXArray, kv: [IrodoriKVCache]
    ) -> MLXArray {
        var x = inProj(xT)
        for (index, block) in blocks.enumerated() {
            x = block(x, modulation: modulation[index], step: step,
                      attentionMask: mask, freqsCis: freqs, kvCacheText: kv[index])
        }
        return outProj(outNorm(x)).asType(.float32)
    }
}
