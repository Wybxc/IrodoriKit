import Foundation

/// Configuration for Irodori TTS — a flow-matching Japanese TTS (Echo-TTS family)
/// over continuous Semantic-DACVAE latents (48 kHz).
/// Mirrors `mlx_audio/tts/models/irodori_tts/config.py`.
struct IrodoriDiTConfig: Codable, Sendable {
    // v5 adds scoped tags and a separate encoder for preceding audio.
    var textTokenizerRepo: String?
    var textSpecialTokens: [String] = []
    var prefixPatchSize: Int = 4
    var prefixMlpRatio: Float = 2.6
    var prefixLayers: Int = 8
    var prefixHeads: Int = 12
    var durationArchitecture: String?
    var prefixDim: Int? = nil
    var flowParameterization: String = "rf_velocity"

    // Shared Semantic-DACVAE latent space
    var latentDim: Int = CodecSpec.dacvae.latentDimension
    var latentPatchSize: Int = 1

    // DiT backbone
    var modelDim: Int = 1280
    var numLayers: Int = 12
    var numHeads: Int = 20
    var mlpRatio: Float = 2.875
    var speakerMlpRatio: Float? = 2.6

    // Text encoder
    var textVocabSize: Int = 99_574
    var textAddBos: Bool = true
    var textDim: Int = 512

    // Independent transcript and caption encoders use the same architecture.
    var textEncoderConfig: IrodoriModernBertConfig? = nil
    var pretrainedProjectorHiddenRatio: Float = 2.0

    // Speaker (reference latent) encoder
    var speakerDim: Int = 768
    var speakerLayers: Int = 8
    var speakerHeads: Int = 12
    var speakerPatchSize: Int = 1

    // Conditioning
    var timestepEmbedDim: Int = 512
    var adalnRank: Int = 192
    var normEps: Float = 1e-5

    // Voice and delivery descriptions
    var captionDim: Int? = nil

    // Duration predictor
    var useDurationPredictor: Bool = false
    var durationHiddenDim: Int = 1024
    var durationLayers: Int = 3

    init() {}

    // MARK: - Resolved properties (mirror config.py)

    var captionDimResolved: Int { captionDim ?? textDim }
    var patchedLatentDim: Int { latentDim * latentPatchSize }
    var speakerPatchedLatentDim: Int { patchedLatentDim * speakerPatchSize }
    var speakerMlpRatioResolved: Float { speakerMlpRatio ?? mlpRatio }

    enum CodingKeys: String, CodingKey {
        case textTokenizerRepo = "text_tokenizer_repo"
        case textSpecialTokens = "text_special_tokens"
        case prefixPatchSize = "prefix_patch_size"
        case prefixMlpRatio = "prefix_mlp_ratio"
        case prefixLayers = "prefix_layers"
        case prefixHeads = "prefix_heads"
        case durationArchitecture = "duration_architecture"
        case prefixDim = "prefix_dim"
        case flowParameterization = "flow_parameterization"
        case latentDim = "latent_dim"
        case latentPatchSize = "latent_patch_size"
        case modelDim = "model_dim"
        case numLayers = "num_layers"
        case numHeads = "num_heads"
        case mlpRatio = "mlp_ratio"
        case speakerMlpRatio = "speaker_mlp_ratio"
        case textVocabSize = "text_vocab_size"
        case textAddBos = "text_add_bos"
        case textDim = "text_dim"
        case textEncoderConfig = "text_encoder_config"
        case pretrainedProjectorHiddenRatio = "pretrained_projector_hidden_ratio"
        case speakerDim = "speaker_dim"
        case speakerLayers = "speaker_layers"
        case speakerHeads = "speaker_heads"
        case speakerPatchSize = "speaker_patch_size"
        case timestepEmbedDim = "timestep_embed_dim"
        case adalnRank = "adaln_rank"
        case normEps = "norm_eps"
        case captionDim = "caption_dim"
        case useDurationPredictor = "use_duration_predictor"
        case durationHiddenDim = "duration_hidden_dim"
        case durationLayers = "duration_layers"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        textTokenizerRepo = try c.decodeIfPresent(String.self, forKey: .textTokenizerRepo)
        textSpecialTokens = try c.decodeIfPresent([String].self, forKey: .textSpecialTokens) ?? []
        prefixPatchSize = try c.decodeIfPresent(Int.self, forKey: .prefixPatchSize) ?? 4
        prefixMlpRatio = try c.decodeIfPresent(Float.self, forKey: .prefixMlpRatio) ?? 2.6
        prefixLayers = try c.decodeIfPresent(Int.self, forKey: .prefixLayers) ?? 8
        prefixHeads = try c.decodeIfPresent(Int.self, forKey: .prefixHeads) ?? 12
        durationArchitecture = try c.decodeIfPresent(String.self, forKey: .durationArchitecture)
        prefixDim = try c.decodeIfPresent(Int.self, forKey: .prefixDim)
        flowParameterization = try c.decodeIfPresent(String.self, forKey: .flowParameterization) ?? "rf_velocity"
        latentDim = try c.decodeIfPresent(Int.self, forKey: .latentDim) ?? CodecSpec.dacvae.latentDimension
        latentPatchSize = try c.decodeIfPresent(Int.self, forKey: .latentPatchSize) ?? 1
        modelDim = try c.decodeIfPresent(Int.self, forKey: .modelDim) ?? 1280
        numLayers = try c.decodeIfPresent(Int.self, forKey: .numLayers) ?? 12
        numHeads = try c.decodeIfPresent(Int.self, forKey: .numHeads) ?? 20
        mlpRatio = try c.decodeIfPresent(Float.self, forKey: .mlpRatio) ?? 2.875
        speakerMlpRatio = try c.decodeIfPresent(Float.self, forKey: .speakerMlpRatio) ?? 2.6
        textVocabSize = try c.decodeIfPresent(Int.self, forKey: .textVocabSize) ?? 99_574
        textAddBos = try c.decodeIfPresent(Bool.self, forKey: .textAddBos) ?? true
        textDim = try c.decodeIfPresent(Int.self, forKey: .textDim) ?? 512
        textEncoderConfig = try c.decodeIfPresent(IrodoriModernBertConfig.self, forKey: .textEncoderConfig)
        pretrainedProjectorHiddenRatio = try c.decodeIfPresent(Float.self, forKey: .pretrainedProjectorHiddenRatio) ?? 2.0
        speakerDim = try c.decodeIfPresent(Int.self, forKey: .speakerDim) ?? 768
        speakerLayers = try c.decodeIfPresent(Int.self, forKey: .speakerLayers) ?? 8
        speakerHeads = try c.decodeIfPresent(Int.self, forKey: .speakerHeads) ?? 12
        speakerPatchSize = try c.decodeIfPresent(Int.self, forKey: .speakerPatchSize) ?? (prefixDim == nil ? 1 : 4)
        timestepEmbedDim = try c.decodeIfPresent(Int.self, forKey: .timestepEmbedDim) ?? 512
        adalnRank = try c.decodeIfPresent(Int.self, forKey: .adalnRank) ?? 192
        normEps = try c.decodeIfPresent(Float.self, forKey: .normEps) ?? 1e-5
        captionDim = try c.decodeIfPresent(Int.self, forKey: .captionDim)
        useDurationPredictor = try c.decodeIfPresent(Bool.self, forKey: .useDurationPredictor) ?? false
        durationHiddenDim = try c.decodeIfPresent(Int.self, forKey: .durationHiddenDim) ?? 1024
        durationLayers = try c.decodeIfPresent(Int.self, forKey: .durationLayers) ?? 3
    }
}

struct IrodoriSamplerConfig: Codable, Sendable {
    // Audio preprocessing and trimming options for v5.
    var refNormalizeDB: Float? = -16
    var refEnsureMax: Bool = true
    var trimTail: Bool = true
    var tailWindowSize: Int = 20
    var tailStdThreshold: Float = 0.05
    var tailMeanThreshold: Float = 0.1

    // Guidance intervals and scales for each caption and for tags.
    var cfgMinTTag: Float = 0.7
    var cfgMinTStyle: Float = 0.7
    var cfgMinTVoice: Float = 0.7
    var cfgScaleTag: Float = 5
    var cfgScaleStyle: Float = 5
    var cfgScaleCaption: Float = 3
    var cfgScaleVoice: Float = 3
    var numSteps: Int = 40
    var cfgScaleText: Float = 3.0
    var cfgScaleSpeaker: Float = 5.0
    /// "independent" (Python default, ~3x memory) or "alternating" (mobile-friendly).
    var cfgGuidanceMode: String = "independent"
    var cfgMinT: Float = 0.5
    var cfgMaxT: Float = 1.0
    var truncationFactor: Float? = nil
    var rescaleK: Float? = nil
    var rescaleSigma: Float? = nil
    var contextKvCache: Bool = true
    var speakerKvScale: Float? = nil
    var speakerKvMinT: Float? = 0.9
    var speakerKvMaxLayers: Int? = nil
    // Sway Sampling
    var tScheduleMode: String = "linear"
    var swayCoeff: Float = -1.0
    // Duration prediction
    var durationScale: Float = 1.0
    var minSeconds: Float = 0.5
    var maxSeconds: Float = 30.0

    init() {}

    enum CodingKeys: String, CodingKey {
        case refNormalizeDB = "ref_normalize_db"
        case refEnsureMax = "ref_ensure_max"
        case trimTail = "trim_tail"
        case tailWindowSize = "tail_window_size"
        case tailStdThreshold = "tail_std_threshold"
        case tailMeanThreshold = "tail_mean_threshold"
        case cfgMinTTag = "cfg_min_t_tag"
        case cfgMinTStyle = "cfg_min_t_style"
        case cfgMinTVoice = "cfg_min_t_voice"
        case cfgScaleTag = "cfg_scale_tag"
        case cfgScaleStyle = "cfg_scale_style"
        case cfgScaleCaption = "cfg_scale_caption"
        case cfgScaleVoice = "cfg_scale_voice"
        case numSteps = "num_steps"
        case cfgScaleText = "cfg_scale_text"
        case cfgScaleSpeaker = "cfg_scale_speaker"
        case cfgGuidanceMode = "cfg_guidance_mode"
        case cfgMinT = "cfg_min_t"
        case cfgMaxT = "cfg_max_t"
        case truncationFactor = "truncation_factor"
        case rescaleK = "rescale_k"
        case rescaleSigma = "rescale_sigma"
        case contextKvCache = "context_kv_cache"
        case speakerKvScale = "speaker_kv_scale"
        case speakerKvMinT = "speaker_kv_min_t"
        case speakerKvMaxLayers = "speaker_kv_max_layers"
        case tScheduleMode = "t_schedule_mode"
        case swayCoeff = "sway_coeff"
        case durationScale = "duration_scale"
        case minSeconds = "min_seconds"
        case maxSeconds = "max_seconds"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        if c.contains(.refNormalizeDB) {
            refNormalizeDB = try c.decodeIfPresent(Float.self, forKey: .refNormalizeDB)
        }
        refEnsureMax = try c.decodeIfPresent(Bool.self, forKey: .refEnsureMax) ?? true
        trimTail = try c.decodeIfPresent(Bool.self, forKey: .trimTail) ?? true
        tailWindowSize = try c.decodeIfPresent(Int.self, forKey: .tailWindowSize) ?? 20
        tailStdThreshold = try c.decodeIfPresent(Float.self, forKey: .tailStdThreshold) ?? 0.05
        tailMeanThreshold = try c.decodeIfPresent(Float.self, forKey: .tailMeanThreshold) ?? 0.1
        cfgMinTTag = try c.decodeIfPresent(Float.self, forKey: .cfgMinTTag) ?? 0.7
        cfgMinTStyle = try c.decodeIfPresent(Float.self, forKey: .cfgMinTStyle) ?? 0.7
        cfgMinTVoice = try c.decodeIfPresent(Float.self, forKey: .cfgMinTVoice) ?? 0.7
        cfgScaleTag = try c.decodeIfPresent(Float.self, forKey: .cfgScaleTag) ?? 5
        cfgScaleStyle = try c.decodeIfPresent(Float.self, forKey: .cfgScaleStyle) ?? 5
        cfgScaleCaption = try c.decodeIfPresent(Float.self, forKey: .cfgScaleCaption) ?? 3
        cfgScaleVoice = try c.decodeIfPresent(Float.self, forKey: .cfgScaleVoice) ?? 3
        numSteps = try c.decodeIfPresent(Int.self, forKey: .numSteps) ?? 40
        cfgScaleText = try c.decodeIfPresent(Float.self, forKey: .cfgScaleText) ?? 3.0
        cfgScaleSpeaker = try c.decodeIfPresent(Float.self, forKey: .cfgScaleSpeaker) ?? 5.0
        cfgGuidanceMode = try c.decodeIfPresent(String.self, forKey: .cfgGuidanceMode) ?? "independent"
        cfgMinT = try c.decodeIfPresent(Float.self, forKey: .cfgMinT) ?? 0.5
        cfgMaxT = try c.decodeIfPresent(Float.self, forKey: .cfgMaxT) ?? 1.0
        truncationFactor = try c.decodeIfPresent(Float.self, forKey: .truncationFactor)
        rescaleK = try c.decodeIfPresent(Float.self, forKey: .rescaleK)
        rescaleSigma = try c.decodeIfPresent(Float.self, forKey: .rescaleSigma)
        contextKvCache = try c.decodeIfPresent(Bool.self, forKey: .contextKvCache) ?? true
        speakerKvScale = try c.decodeIfPresent(Float.self, forKey: .speakerKvScale)
        speakerKvMinT = try c.decodeIfPresent(Float.self, forKey: .speakerKvMinT) ?? 0.9
        speakerKvMaxLayers = try c.decodeIfPresent(Int.self, forKey: .speakerKvMaxLayers)
        tScheduleMode = try c.decodeIfPresent(String.self, forKey: .tScheduleMode) ?? "linear"
        swayCoeff = try c.decodeIfPresent(Float.self, forKey: .swayCoeff) ?? -1.0
        durationScale = try c.decodeIfPresent(Float.self, forKey: .durationScale) ?? 1.0
        minSeconds = try c.decodeIfPresent(Float.self, forKey: .minSeconds) ?? 0.5
        maxSeconds = try c.decodeIfPresent(Float.self, forKey: .maxSeconds) ?? 30.0
    }
}

/// Architecture generation. v4.0 and v4.1 have the same tensor layout.
public enum ModelFamily: Int, Codable, Sendable {
    case v4 = 4, v5 = 5
}

struct IrodoriTTSConfig: Codable, Sendable {
    var codecID: CodecID = .dacvae
    var codec: CodecSpec { .dacvae }
    var minFrames: Int = CodecSpec.dacvae.frameRate
    var maxReferenceSeconds: Double = 30
    var referenceFrames: Int { codec.frames(seconds: maxReferenceSeconds) }
    var maxPrefixFrames: Int = 1500
    var maxClipFrames: Int = 1500
    var maxStyleLength: Int = 256
    var maxVoiceLength: Int = 256
    var maxCaptionLength: Int = 512
    var modelVersion: Int? = nil
    var family: ModelFamily { modelVersion == 4 ? .v4 : .v5 }
    var sampleRate: Int = CodecSpec.dacvae.sampleRate
    var maxTextLength: Int = 256
    /// DACVAE hop_length = 2*8*10*12 = 1920 (48 kHz)
    var audioDownsampleFactor: Int = CodecSpec.dacvae.hopLength
    var dit: IrodoriDiTConfig = IrodoriDiTConfig()
    var sampler: IrodoriSamplerConfig = IrodoriSamplerConfig()
    // Assigned from the actual projections, never from repository or file names.
    var generator: GeneratorKind = .rf
    var profile: ModelProfile {
        ModelProfile(codecID: codec.id, family: family, generator: generator, samplingSteps: sampler.numSteps, capabilities: capabilities)
    }
    var capabilities: ModelCapabilities { .small(family: family, generator: generator, maxReferenceSeconds: maxReferenceSeconds) }

    init() {}

    enum CodingKeys: String, CodingKey {
        case codecID = "codec_id"
        case minFrames = "min_frames"
        case maxReferenceSeconds = "ref_max_seconds"
        case maxPrefixFrames = "max_prefix_frames"
        case maxClipFrames = "max_clip_frames"
        case maxCaptionLength = "max_caption_length"
        case maxStyleLength = "max_style_length"
        case maxVoiceLength = "max_voice_length"
        case modelVersion = "model_version"
        case sampleRate = "sample_rate"
        case maxTextLength = "max_text_length"
        case audioDownsampleFactor = "audio_downsample_factor"
        case dit
        case sampler
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        codecID = try c.decodeIfPresent(CodecID.self, forKey: .codecID) ?? .dacvae
        try codec.require(codecID)
        if let cap = try c.decodeIfPresent(Double.self, forKey: .maxReferenceSeconds), cap > 0 {
            maxReferenceSeconds = min(cap, 120)
        }
        minFrames = try c.decodeIfPresent(Int.self, forKey: .minFrames) ?? codec.frameRate
        maxPrefixFrames = try c.decodeIfPresent(Int.self, forKey: .maxPrefixFrames) ?? 1500
        maxClipFrames = try c.decodeIfPresent(Int.self, forKey: .maxClipFrames) ?? 1500
        maxStyleLength = try c.decodeIfPresent(Int.self, forKey: .maxStyleLength) ?? 256
        maxVoiceLength = try c.decodeIfPresent(Int.self, forKey: .maxVoiceLength) ?? 256
        maxCaptionLength = try c.decodeIfPresent(Int.self, forKey: .maxCaptionLength) ?? 512
        modelVersion = try c.decodeIfPresent(Int.self, forKey: .modelVersion)
        sampleRate = try c.decodeIfPresent(Int.self, forKey: .sampleRate) ?? codec.sampleRate
        audioDownsampleFactor = try c.decodeIfPresent(Int.self, forKey: .audioDownsampleFactor) ?? codec.hopLength
        dit = try c.decodeIfPresent(IrodoriDiTConfig.self, forKey: .dit) ?? IrodoriDiTConfig()
        sampler = try c.decodeIfPresent(IrodoriSamplerConfig.self, forKey: .sampler) ?? IrodoriSamplerConfig()
        maxTextLength = try c.decodeIfPresent(Int.self, forKey: .maxTextLength) ?? 1024
        let sc = try? c.nestedContainer(keyedBy: IrodoriSamplerConfig.CodingKeys.self, forKey: .sampler)
        if try sc?.decodeIfPresent(Float.self, forKey: .maxSeconds) == nil {
            sampler.maxSeconds = Float(maxClipFrames) / Float(codec.frameRate)
        }
        if dit.prefixDim == nil && dit.durationArchitecture == "token_sum_dual_adarn_zero_no_aux" {
            guard modelVersion == nil || modelVersion == 4, dit.speakerPatchSize == 4,
                  dit.textSpecialTokens.isEmpty, maxCaptionLength > 0 else {
                throw IrodoriTTSError.weights("Incompatible Irodori v4 Small configuration")
            }
            modelVersion = 4
            sampler.cfgMinTVoice = sampler.cfgMinT
            sampler.cfgScaleVoice = sampler.cfgScaleCaption
            if try sc?.decodeIfPresent(Float.self, forKey: .maxSeconds) == nil { sampler.maxSeconds = 30 }
        } else if modelVersion != 5 || dit.prefixDim == nil {
            throw IrodoriTTSError.weights("Expected Irodori v4 or v5 Small metadata")
        }
        try validate()
        // Upstream may save the encoder configuration before or after adding the control tokens.
        if var encoder = dit.textEncoderConfig, !dit.textSpecialTokens.isEmpty {
            let (size, overflow) = dit.textVocabSize.addingReportingOverflow(dit.textSpecialTokens.count)
            guard !overflow, encoder.vocabSize == dit.textVocabSize || encoder.vocabSize == size else {
                throw IrodoriTTSError.weights("Text encoder vocabulary does not match the checkpoint's base vocabulary and control tokens")
            }
            encoder.vocabSize = size
            dit.textEncoderConfig = encoder
        }
    }

    private func validate() throws {
        guard sampleRate == codec.sampleRate, audioDownsampleFactor == codec.hopLength,
              dit.latentDim == codec.latentDimension,
              maxPrefixFrames > 0, minFrames > 0, maxClipFrames >= minFrames, maxClipFrames <= 1500 else {
            throw IrodoriTTSError.generation("Invalid Irodori audio settings")
        }
        guard (dit.flowParameterization == "rf_velocity" && sampler.numSteps == 40)
                || (dit.flowParameterization == "meanflow" && [4, 40].contains(sampler.numSteps)) else {
            throw IrodoriTTSError.weights("Unsupported v4 or v5 Small flow parameterization or step count.")
        }
        guard sampler.minSeconds > 0, sampler.maxSeconds >= sampler.minSeconds,
              sampler.durationScale > 0, (sampler.speakerKvScale ?? 1) > 0, (sampler.speakerKvMaxLayers ?? 0) >= 0,
              (0...1).contains(sampler.speakerKvMinT ?? 0.9), sampler.tailWindowSize > 0,
              ["independent", "alternating"].contains(sampler.cfgGuidanceMode),
              ["linear", "sway"].contains(sampler.tScheduleMode) else {
            throw IrodoriTTSError.generation("Invalid Irodori sampler settings")
        }
        func validHeads(_ width: Int, _ heads: Int) -> Bool {
            width > 0 && heads > 0 && width % heads == 0 && (width / heads).isMultiple(of: 2)
        }
        guard let text = dit.textEncoderConfig, text.modelType == "modernbert",
              validHeads(text.hiddenSize, text.numAttentionHeads), text.numHiddenLayers > 0,
              validHeads(dit.modelDim, dit.numHeads), validHeads(dit.speakerDim, dit.speakerHeads),
              dit.prefixDim.map({ validHeads($0, dit.prefixHeads) }) ?? (family == .v4),
              maxVoiceLength > 0, maxStyleLength > 0, maxTextLength > 0, dit.textVocabSize > 0,
              dit.prefixPatchSize > 0, dit.speakerPatchSize > 0, dit.latentDim > 0, dit.latentPatchSize == 1,
              dit.prefixLayers >= 0, dit.numLayers > 0, dit.speakerLayers >= 0, dit.durationLayers >= 0,
              dit.timestepEmbedDim > 0, dit.timestepEmbedDim.isMultiple(of: 2) else {
            throw IrodoriTTSError.generation("Invalid Irodori encoder or DiT configuration")
        }
    }
}

/// Configuration of each pretrained ModernBERT backbone
/// checkpoints (`dit.text_encoder_config`, a HuggingFace `ModernBertConfig`).
/// Mirrors `mlx_audio/tts/models/irodori_tts/modernbert.py` `ModernBertConfig`.
struct IrodoriModernBertConfig: Codable, Sendable {
    var modelType: String = "modernbert"
    var vocabSize: Int = 102_400
    var hiddenSize: Int = 768
    var intermediateSize: Int = 3072
    var numHiddenLayers: Int = 25
    var numAttentionHeads: Int = 12
    var hiddenActivation: String = "gelu"
    var normEps: Float = 1e-5
    var normBias: Bool = false
    var attentionBias: Bool = false
    var mlpBias: Bool = false
    var globalAttnEveryNLayers: Int = 3
    var localAttention: Int = 128
    var globalRopeTheta: Float = 160_000
    var localRopeTheta: Float = 10_000
    var maxPositionEmbeddings: Int = 8192
    var padTokenId: Int = 3
    var bosTokenId: Int = 1
    var eosTokenId: Int = 2

    init() {}

    var headDim: Int { hiddenSize / numAttentionHeads }

    func isGlobalLayer(_ layerIdx: Int) -> Bool {
        globalAttnEveryNLayers == 0 || layerIdx % globalAttnEveryNLayers == 0
    }

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case hiddenActivation = "hidden_activation"
        case normEps = "norm_eps"
        case normBias = "norm_bias"
        case attentionBias = "attention_bias"
        case mlpBias = "mlp_bias"
        case globalAttnEveryNLayers = "global_attn_every_n_layers"
        case localAttention = "local_attention"
        case globalRopeTheta = "global_rope_theta"
        case localRopeTheta = "local_rope_theta"
        case ropeParameters = "rope_parameters"
        case maxPositionEmbeddings = "max_position_embeddings"
        case padTokenId = "pad_token_id"
        case bosTokenId = "bos_token_id"
        case eosTokenId = "eos_token_id"
    }

    private struct RopeParameters: Codable, Sendable {
        let ropeTheta: Float?
        enum CodingKeys: String, CodingKey { case ropeTheta = "rope_theta" }
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "modernbert"
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 102_400
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 768
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 3072
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 25
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 12
        hiddenActivation = try c.decodeIfPresent(String.self, forKey: .hiddenActivation) ?? "gelu"
        normEps = try c.decodeIfPresent(Float.self, forKey: .normEps) ?? 1e-5
        normBias = try c.decodeIfPresent(Bool.self, forKey: .normBias) ?? false
        attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        mlpBias = try c.decodeIfPresent(Bool.self, forKey: .mlpBias) ?? false
        globalAttnEveryNLayers = try c.decodeIfPresent(Int.self, forKey: .globalAttnEveryNLayers) ?? 3
        localAttention = try c.decodeIfPresent(Int.self, forKey: .localAttention) ?? 128
        maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 8192
        padTokenId = try c.decodeIfPresent(Int.self, forKey: .padTokenId) ?? 3
        bosTokenId = try c.decodeIfPresent(Int.self, forKey: .bosTokenId) ?? 1
        eosTokenId = try c.decodeIfPresent(Int.self, forKey: .eosTokenId) ?? 2
        // transformers >= 5 nests the per-layer-type RoPE settings; earlier
        // releases exposed flat global_/local_rope_theta keys.
        let rope = try? c.decodeIfPresent([String: RopeParameters].self, forKey: .ropeParameters)
        globalRopeTheta = try c.decodeIfPresent(Float.self, forKey: .globalRopeTheta)
            ?? rope?["full_attention"]?.ropeTheta ?? 160_000
        localRopeTheta = try c.decodeIfPresent(Float.self, forKey: .localRopeTheta)
            ?? rope?["sliding_attention"]?.ropeTheta ?? 10_000
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType)
        try c.encode(vocabSize, forKey: .vocabSize)
        try c.encode(hiddenSize, forKey: .hiddenSize)
        try c.encode(intermediateSize, forKey: .intermediateSize)
        try c.encode(numHiddenLayers, forKey: .numHiddenLayers)
        try c.encode(numAttentionHeads, forKey: .numAttentionHeads)
        try c.encode(hiddenActivation, forKey: .hiddenActivation)
        try c.encode(normEps, forKey: .normEps)
        try c.encode(normBias, forKey: .normBias)
        try c.encode(attentionBias, forKey: .attentionBias)
        try c.encode(mlpBias, forKey: .mlpBias)
        try c.encode(globalAttnEveryNLayers, forKey: .globalAttnEveryNLayers)
        try c.encode(localAttention, forKey: .localAttention)
        try c.encode(globalRopeTheta, forKey: .globalRopeTheta)
        try c.encode(localRopeTheta, forKey: .localRopeTheta)
        try c.encode(maxPositionEmbeddings, forKey: .maxPositionEmbeddings)
        try c.encode(padTokenId, forKey: .padTokenId)
        try c.encode(bosTokenId, forKey: .bosTokenId)
        try c.encode(eosTokenId, forKey: .eosTokenId)
    }
}
