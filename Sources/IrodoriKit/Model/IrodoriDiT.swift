import Foundation
import MLX
import MLXNN

// MARK: - Irodori DiT (MLX Swift port of mlx_audio/tts/models/irodori_tts/model.py)
//
// Reuses Echo TTS primitives where the math and weight keys are identical:
//   EchoRMSNorm == RMSNorm, EchoLowRankAdaLN == LowRankAdaLN, EchoMLP == SwiGLU,
//   EchoSelfAttention == SelfAttention (non-causal), EchoEncoderTransformerBlock == TextBlock,
//   echoTtsPrecomputeFreqsCis / echoTtsApplyRotaryEmb / echoTtsTimestepEmbedding.

typealias IrodoriKVCache = (keys: MLXArray, values: MLXArray)

// MARK: - Helpers

/// Convert boolean mask (B, Sq, Sk) to additive float mask (B, 1, Sq, Sk).
func irodoriBoolToAdditiveMask(_ mask: MLXArray) -> MLXArray {
    let zero = MLXArray.zeros(mask.shape, dtype: .float32)
    let negInf = MLXArray.full(mask.shape, values: MLXArray(-1e9), dtype: .float32)
    return MLX.where(mask, zero, negInf).expandedDimensions(axis: 1)
}

// MARK: - Joint attention

/// Joint attention over latent self-tokens, text context, and speaker/caption context.
/// Half-RoPE: RoPE applied to the first half of attention heads.
/// speakerCtxDim and/or captionCtxDim may be provided independently;
/// dual mode (v3 VoiceDesign) sets both.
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
        return MLX.concatenated([rotated, y[0..., 0..., half..., 0...]], axis: 2)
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
        textMask: MLXArray,
        freqsCis: EchoTTSRotaryCache,
        kvCacheText: IrodoriKVCache,
        kvCacheSpeaker: IrodoriKVCache?,
        speakerMask: MLXArray?,
        kvCacheCaption: IrodoriKVCache?,
        captionMask: MLXArray?,
        startPos: Int
    ) -> MLXArray {
        let bsz = x.shape[0]
        let seqLen = x.shape[1]

        var q = wq(x).reshaped([bsz, seqLen, numHeads, headDim])
        var kSelf = wk(x).reshaped([bsz, seqLen, numHeads, headDim])
        let vSelf = wv(x).reshaped([bsz, seqLen, numHeads, headDim])
        let gateValues = gate(x)

        q = qNorm(q)
        kSelf = kNorm(kSelf)

        let qFreqs = (
            cos: freqsCis.cos[startPos ..< (startPos + seqLen)],
            sin: freqsCis.sin[startPos ..< (startPos + seqLen)]
        )
        q = applyRotaryHalf(q, freqsCis: qFreqs)
        kSelf = applyRotaryHalf(kSelf, freqsCis: qFreqs)

        let selfMask = MLXArray.ones([bsz, seqLen], dtype: .bool)
        var kParts = [kSelf, kvCacheText.keys]
        var vParts = [vSelf, kvCacheText.values]
        var maskParts = [selfMask, textMask]

        if let kvCacheSpeaker, let speakerMask {
            kParts.append(kvCacheSpeaker.keys)
            vParts.append(kvCacheSpeaker.values)
            maskParts.append(speakerMask)
        }
        if let kvCacheCaption, let captionMask {
            kParts.append(kvCacheCaption.keys)
            vParts.append(kvCacheCaption.values)
            maskParts.append(captionMask)
        }

        let keys = MLX.concatenated(kParts, axis: 1)
        let values = MLX.concatenated(vParts, axis: 1)
        let fullMask = MLX.concatenated(maskParts, axis: 1)
        let attentionMask = irodoriBoolToAdditiveMask(
            MLX.broadcast(fullMask.expandedDimensions(axis: 1), to: [bsz, seqLen, fullMask.shape[1]])
        )

        let output = MLXFast.scaledDotProductAttention(
            queries: q.transposed(0, 2, 1, 3),
            keys: keys.transposed(0, 2, 1, 3),
            values: values.transposed(0, 2, 1, 3),
            scale: scale,
            mask: attentionMask
        )
        let merged = output.transposed(0, 2, 1, 3).reshaped([bsz, seqLen, numHeads * headDim])
        return wo(merged * sigmoid(gateValues))
    }
}

// MARK: - Encoders
/// Thin wrapper around the pretrained encoder shared by the text and caption
/// projectors (v4: ModernBERT-ja-310m). Keeps the checkpoint's
/// `pretrained_text_backbone.backbone.*` key layout.
final class IrodoriPretrainedTextBackbone: Module {
    let hiddenSize: Int

    @ModuleInfo(key: "backbone") var backbone: IrodoriModernBertEncoder

    init(config: IrodoriModernBertConfig) throws {
        // v4-Large's T5Gemma2 encoder is not ported.
        guard config.modelType.trimmingCharacters(in: .whitespaces).lowercased() != "t5gemma2" else {
            throw IrodoriTTSError.generation("Irodori-TTS v4-Large (T5Gemma2 text encoder) is not supported")
        }
        self.hiddenSize = config.hiddenSize
        self._backbone = ModuleInfo(wrappedValue: try IrodoriModernBertEncoder(config: config))
    }

    func callAsFunction(_ inputIDs: MLXArray, mask: MLXArray?) -> MLXArray {
        let state = backbone(inputIDs, mask: mask)
        guard let mask else { return state }
        return state * mask.expandedDimensions(axis: -1).asType(state.dtype)
    }
}

/// Projects the shared pretrained backbone output into a condition space (v4).
/// `linear` is a plain projection; `residual_mlp` adds a SiLU residual branch on top.
final class IrodoriPretrainedConditionProjector: Module {
    let isResidualMLP: Bool

    @ModuleInfo(key: "projector") var projector: Linear
    @ModuleInfo(key: "residual_norm") var residualNorm: EchoRMSNorm?
    @ModuleInfo(key: "residual_up") var residualUp: Linear?
    @ModuleInfo(key: "residual_down") var residualDown: Linear?

    init(backboneDim: Int, outputDim: Int, projectorType: String, hiddenRatio: Float, normEps: Float) throws {
        let type = projectorType.trimmingCharacters(in: .whitespaces).lowercased()
        guard type == "linear" || type == "residual_mlp" else {
            throw IrodoriTTSError.generation(
                "pretrained projector type must be 'linear' or 'residual_mlp', got \(projectorType)")
        }
        self.isResidualMLP = type == "residual_mlp"
        self._projector = ModuleInfo(wrappedValue: Linear(backboneDim, outputDim, bias: true))
        let hiddenDim = max(1, Int((Float(outputDim) * hiddenRatio).rounded()))
        self._residualNorm = ModuleInfo(wrappedValue: isResidualMLP ? EchoRMSNorm(dimensions: backboneDim, eps: normEps) : nil)
        self._residualUp = ModuleInfo(wrappedValue: isResidualMLP ? Linear(backboneDim, hiddenDim, bias: true) : nil)
        self._residualDown = ModuleInfo(wrappedValue: isResidualMLP ? Linear(hiddenDim, outputDim, bias: true) : nil)
    }

    /// `state` is the (masked) backbone output, shared between the text and caption projectors.
    func callAsFunction(_ state: MLXArray, mask: MLXArray?) -> MLXArray {
        var projected = projector(state)
        if let residualNorm, let residualUp, let residualDown {
            projected = projected + residualDown(silu(residualUp(residualNorm(state))))
        }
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

    func callAsFunction(
        _ x: MLXArray,
        condEmbed: MLXArray,
        textMask: MLXArray,
        freqsCis: EchoTTSRotaryCache,
        kvCacheText: IrodoriKVCache,
        kvCacheSpeaker: IrodoriKVCache?,
        speakerMask: MLXArray?,
        kvCacheCaption: IrodoriKVCache?,
        captionMask: MLXArray?,
        startPos: Int
    ) -> MLXArray {
        let (attentionInput, attentionGate) = attentionAdaLN(x, condEmbed: condEmbed)
        let attended = attention(
            attentionInput,
            textMask: textMask,
            freqsCis: freqsCis,
            kvCacheText: kvCacheText,
            kvCacheSpeaker: kvCacheSpeaker,
            speakerMask: speakerMask,
            kvCacheCaption: kvCacheCaption,
            captionMask: captionMask,
            startPos: startPos
        )
        let withAttention = x + attentionGate * attended

        let (mlpInput, mlpGate) = mlpAdaLN(withAttention, condEmbed: condEmbed)
        return withAttention + mlpGate * mlp(mlpInput)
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

    /// Separate ModernBERT backbones encode the transcript and captions.
    @ModuleInfo(key: "pretrained_text_backbone") var pretrainedTextBackbone: IrodoriPretrainedTextBackbone?
    @ModuleInfo(key: "text_encoder") var textEncoder: Module
    @ModuleInfo(key: "text_norm") var textNorm: EchoRMSNorm
    @ModuleInfo(key: "speaker_encoder") var speakerEncoder: IrodoriReferenceLatentEncoder?
    @ModuleInfo(key: "speaker_norm") var speakerNorm: EchoRMSNorm?
    /// Same split as `textEncoder`.
    @ModuleInfo(key: "caption_encoder") var captionEncoder: Module?
    @ModuleInfo(key: "caption_norm") var captionNorm: EchoRMSNorm?
    @ModuleInfo var pretrainedCaptionBackbone: IrodoriPretrainedTextBackbone?
    @ModuleInfo var styleEncoder: IrodoriPretrainedConditionProjector?
    @ModuleInfo var styleNorm: EchoRMSNorm?
    @ModuleInfo var prefixEncoder: IrodoriReferenceLatentEncoder?
    @ModuleInfo var prefixNorm: EchoRMSNorm?
    @ModuleInfo var v5Duration: IrodoriV5Duration?
    @ModuleInfo(key: "cond_module") var condModule: EchoSequential
    /// MeanFlow only: interval-length (delta_t = t - r) conditioning, added to cond_module's output.
    @ModuleInfo(key: "delta_cond_module") var deltaCondModule: EchoSequential?
    @ModuleInfo(key: "in_proj") var inProj: Linear
    @ModuleInfo(key: "blocks") var blocks: [IrodoriDiffusionBlock]
    @ModuleInfo(key: "out_norm") var outNorm: EchoRMSNorm
    @ModuleInfo(key: "out_proj") var outProj: Linear

    init(cfg: IrodoriDiTConfig) throws {
        self.cfg = cfg
        self.headDim = cfg.modelDim / cfg.numHeads

        let flow = cfg.flowParameterization.trimmingCharacters(in: .whitespaces).lowercased()
        guard flow == "rf_velocity" || flow == "meanflow" else {
            throw IrodoriTTSError.generation(
                "flow_parameterization must be 'rf_velocity' or 'meanflow', got \(cfg.flowParameterization)")
        }


        guard let encoder = cfg.textEncoderConfig, let width = cfg.prefixDim else {
            throw IrodoriTTSError.weights("Expected v5 text and prefix encoders")
        }
        func projector(_ dim: Int) throws -> IrodoriPretrainedConditionProjector {
            try IrodoriPretrainedConditionProjector(
                backboneDim: encoder.hiddenSize, outputDim: dim, projectorType: cfg.pretrainedProjectorType,
                hiddenRatio: cfg.pretrainedProjectorHiddenRatio, normEps: cfg.normEps)
        }
        _pretrainedTextBackbone = ModuleInfo(wrappedValue: try IrodoriPretrainedTextBackbone(config: encoder))
        _textEncoder = ModuleInfo(wrappedValue: try projector(cfg.textDim))
        _textNorm = ModuleInfo(wrappedValue: EchoRMSNorm(dimensions: cfg.textDim, eps: cfg.normEps))
        let speakerCtxDim = cfg.speakerDim
        let captionCtxDim = cfg.captionDimResolved
        _speakerEncoder = ModuleInfo(wrappedValue: IrodoriReferenceLatentEncoder(
            inDim: cfg.speakerPatchedLatentDim, dim: cfg.speakerDim, heads: cfg.speakerHeads,
            numLayers: cfg.speakerLayers, mlpRatio: cfg.speakerMlpRatioResolved, normEps: cfg.normEps))
        _speakerNorm = ModuleInfo(wrappedValue: EchoRMSNorm(dimensions: cfg.speakerDim, eps: cfg.normEps))
        _captionEncoder = ModuleInfo(wrappedValue: try projector(cfg.captionDimResolved))
        _captionNorm = ModuleInfo(wrappedValue: EchoRMSNorm(dimensions: cfg.captionDimResolved, eps: cfg.normEps))
        _pretrainedCaptionBackbone = ModuleInfo(wrappedValue: try IrodoriPretrainedTextBackbone(config: encoder))
        _styleEncoder = ModuleInfo(wrappedValue: try IrodoriPretrainedConditionProjector(
            backboneDim: encoder.hiddenSize, outputDim: cfg.captionDimResolved,
            projectorType: cfg.pretrainedProjectorType, hiddenRatio: cfg.pretrainedProjectorHiddenRatio,
            normEps: cfg.normEps))
        _styleNorm = ModuleInfo(wrappedValue: EchoRMSNorm(dimensions: cfg.captionDimResolved, eps: cfg.normEps))
        _prefixEncoder = ModuleInfo(wrappedValue: IrodoriReferenceLatentEncoder(
            inDim: cfg.latentDim * cfg.prefixPatchSize, dim: width, heads: cfg.prefixHeads,
            numLayers: cfg.prefixLayers, mlpRatio: cfg.prefixMlpRatio, normEps: cfg.normEps))
        _prefixNorm = ModuleInfo(wrappedValue: EchoRMSNorm(dimensions: width, eps: cfg.normEps))
        _v5Duration = ModuleInfo(wrappedValue: cfg.useDurationPredictor ? IrodoriV5Duration(cfg) : nil)

        self._condModule = ModuleInfo(wrappedValue: EchoSequential([
            Linear(cfg.timestepEmbedDim, cfg.modelDim, bias: false),
            SiLU(),
            Linear(cfg.modelDim, cfg.modelDim, bias: false),
            SiLU(),
            Linear(cfg.modelDim, cfg.modelDim * 3, bias: false),
        ]))
        self._deltaCondModule = ModuleInfo(wrappedValue: cfg.useMeanflow ? EchoSequential([
            Linear(cfg.timestepEmbedDim, cfg.modelDim, bias: false),
            SiLU(),
            Linear(cfg.modelDim, cfg.modelDim, bias: false),
            SiLU(),
            Linear(cfg.modelDim, cfg.modelDim * 3, bias: false),
        ]) : nil)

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
        self._outProj = ModuleInfo(wrappedValue: Linear(cfg.modelDim, cfg.patchedLatentDim, bias: true))
    }


    /// V5 projects all conditions once, then selects CFG branches via the cached mask.
    func forwardWithConditions(
        xT: MLXArray, t: MLXArray, textMask: MLXArray, kvText: [IrodoriKVCache],
        startPos: Int, deltaT: MLXArray?
    ) throws -> MLXArray {
        let tEmbed = echoTtsTimestepEmbedding(t, embedSize: cfg.timestepEmbedDim).asType(xT.dtype)
        var condEmbed = condModule(tEmbed)
        if let deltaCondModule {
            guard let deltaT else {
                throw IrodoriTTSError.generation("deltaT is required for a MeanFlow forward pass.")
            }
            let deltaEmbed = echoTtsTimestepEmbedding(deltaT, embedSize: cfg.timestepEmbedDim).asType(xT.dtype)
            condEmbed = condEmbed + deltaCondModule(deltaEmbed)
        } else if deltaT != nil {
            throw IrodoriTTSError.generation("deltaT was provided to an RF velocity model.")
        }
        condEmbed = condEmbed.expandedDimensions(axis: 1) // (B, 1, 3*modelDim)

        var x = inProj(xT)
        let freqs = echoTtsPrecomputeFreqsCis(dim: headDim, end: startPos + x.shape[1])


        for (index, block) in blocks.enumerated() {
            x = block(x, condEmbed: condEmbed, textMask: textMask,
                      freqsCis: freqs, kvCacheText: kvText[index],
                      kvCacheSpeaker: nil, speakerMask: nil, kvCacheCaption: nil,
                      captionMask: nil, startPos: startPos)
        }
        return outProj(outNorm(x)).asType(.float32)
    }
}
