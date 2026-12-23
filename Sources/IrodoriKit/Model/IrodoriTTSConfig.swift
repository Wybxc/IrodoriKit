import Foundation

/// Configuration for Irodori TTS — a flow-matching Japanese TTS (Echo-TTS family)
/// over continuous Semantic-DACVAE latents (48 kHz).
/// Mirrors `mlx_audio/tts/models/irodori_tts/config.py`.
struct IrodoriDiTConfig: Codable, Sendable {
    // v5 adds scoped tags and a separate encoder for preceding audio.
    var textSpecialTokens: [String] = []
    var prefixPatchSize: Int = 4
    var prefixMlpRatio: Float = 2.6
    var prefixLayers: Int = 8
    var prefixHeads: Int = 12
    var prefixDim: Int? = nil
    // Flow parameterization: "rf_velocity" (standard RF, 40-step default) or
    // "meanflow" (MeanFlow distillation target, 4-step default). MeanFlow
    // checkpoints add a delta_cond_module conditioned on the interval length (t - r).
    var flowParameterization: String = "rf_velocity"

    // Audio latent dimensions (v2/v3: 32-dim Semantic-DACVAE, v1: 128-dim DACVAE)
    var latentDim: Int = 32
    var latentPatchSize: Int = 1

    // DiT backbone
    var modelDim: Int = 1280
    var numLayers: Int = 12
    var numHeads: Int = 20
    var mlpRatio: Float = 2.875
    var textMlpRatio: Float? = 2.6
    var speakerMlpRatio: Float? = 2.6

    // Text encoder
    var textVocabSize: Int = 99_574
    var textTokenizerRepo: String = "llm-jp/llm-jp-3-150m"
    var textAddBos: Bool = true
    var textDim: Int = 512
    var textLayers: Int = 10
    var textHeads: Int = 8

    // Pretrained text encoder (v4): a shared ModernBERT backbone feeds separate
    // text/caption projectors instead of the two scratch-trained encoders.
    var textEncoderType: String = "scratch"
    var textEncoderRevision: String? = nil
    var textEncoderConfig: IrodoriModernBertConfig? = nil
    var pretrainedProjectorType: String = "linear"
    var pretrainedProjectorHiddenRatio: Float = 2.0
    var pretrainedProjectorDropout: Float = 0.0

    // Speaker (reference latent) encoder
    var speakerDim: Int = 768
    var speakerLayers: Int = 8
    var speakerHeads: Int = 12
    var speakerPatchSize: Int = 1

    // Conditioning
    var timestepEmbedDim: Int = 512
    var adalnRank: Int = 192
    var normEps: Float = 1e-5

    // Caption (Voice Design) conditioning — can coexist with speaker (v3 VoiceDesign dual mode)
    var useCaptionCondition: Bool = false
    var useSpeakerCondition: Bool? = nil
    var captionVocabSize: Int? = nil
    var captionTokenizerRepo: String? = nil
    var captionAddBos: Bool? = nil
    var captionDim: Int? = nil
    var captionLayers: Int? = nil
    var captionHeads: Int? = nil
    var captionMlpRatio: Float? = nil

    // Duration predictor (v3)
    var useDurationPredictor: Bool = false
    var durationAuxDim: Int = 14
    var durationHiddenDim: Int = 1024
    var durationLayers: Int = 3
    var durationDropout: Float = 0.1
    var durationAttentionHeads: Int = 8
    var durationArchitecture: String = "token_sum_adarn_zero_no_aux"
    var durationTokenInitFrames: Float = 9.0
    var durationSpeakerFusion: String = "adarn_zero"
    var durationCaptionFusion: String = "adarn_zero"
    var durationCaptionPooling: String = "masked_mean"

    init() {}

    // MARK: - Resolved properties (mirror config.py)

    var usePretrainedTextEncoder: Bool {
        textEncoderType.trimmingCharacters(in: .whitespaces).lowercased() == "pretrained"
    }
    var useMeanflow: Bool {
        flowParameterization.trimmingCharacters(in: .whitespaces).lowercased() == "meanflow"
    }

    var useSpeakerConditionResolved: Bool {
        useSpeakerCondition ?? !useCaptionCondition
    }
    var captionVocabSizeResolved: Int { captionVocabSize ?? textVocabSize }
    var captionTokenizerRepoResolved: String { captionTokenizerRepo ?? textTokenizerRepo }
    var captionAddBosResolved: Bool { captionAddBos ?? textAddBos }
    var captionDimResolved: Int { captionDim ?? textDim }
    var captionLayersResolved: Int { captionLayers ?? textLayers }
    var captionHeadsResolved: Int { captionHeads ?? textHeads }
    var captionMlpRatioResolved: Float { captionMlpRatio ?? textMlpRatioResolved }
    var patchedLatentDim: Int { latentDim * latentPatchSize }
    var speakerPatchedLatentDim: Int { patchedLatentDim * speakerPatchSize }
    var textMlpRatioResolved: Float { textMlpRatio ?? mlpRatio }
    var speakerMlpRatioResolved: Float { speakerMlpRatio ?? mlpRatio }

    enum CodingKeys: String, CodingKey {
        case textSpecialTokens = "text_special_tokens"
        case prefixPatchSize = "prefix_patch_size"
        case prefixMlpRatio = "prefix_mlp_ratio"
        case prefixLayers = "prefix_layers"
        case prefixHeads = "prefix_heads"
        case prefixDim = "prefix_dim"
        case flowParameterization = "flow_parameterization"
        case latentDim = "latent_dim"
        case latentPatchSize = "latent_patch_size"
        case modelDim = "model_dim"
        case numLayers = "num_layers"
        case numHeads = "num_heads"
        case mlpRatio = "mlp_ratio"
        case textMlpRatio = "text_mlp_ratio"
        case speakerMlpRatio = "speaker_mlp_ratio"
        case textVocabSize = "text_vocab_size"
        case textTokenizerRepo = "text_tokenizer_repo"
        case textAddBos = "text_add_bos"
        case textDim = "text_dim"
        case textLayers = "text_layers"
        case textHeads = "text_heads"
        case textEncoderType = "text_encoder_type"
        case textEncoderRevision = "text_encoder_revision"
        case textEncoderConfig = "text_encoder_config"
        case pretrainedProjectorType = "pretrained_projector_type"
        case pretrainedProjectorHiddenRatio = "pretrained_projector_hidden_ratio"
        case pretrainedProjectorDropout = "pretrained_projector_dropout"
        case speakerDim = "speaker_dim"
        case speakerLayers = "speaker_layers"
        case speakerHeads = "speaker_heads"
        case speakerPatchSize = "speaker_patch_size"
        case timestepEmbedDim = "timestep_embed_dim"
        case adalnRank = "adaln_rank"
        case normEps = "norm_eps"
        case useCaptionCondition = "use_caption_condition"
        case useSpeakerCondition = "use_speaker_condition"
        case captionVocabSize = "caption_vocab_size"
        case captionTokenizerRepo = "caption_tokenizer_repo"
        case captionAddBos = "caption_add_bos"
        case captionDim = "caption_dim"
        case captionLayers = "caption_layers"
        case captionHeads = "caption_heads"
        case captionMlpRatio = "caption_mlp_ratio"
        case useDurationPredictor = "use_duration_predictor"
        case durationAuxDim = "duration_aux_dim"
        case durationHiddenDim = "duration_hidden_dim"
        case durationLayers = "duration_layers"
        case durationDropout = "duration_dropout"
        case durationAttentionHeads = "duration_attention_heads"
        case durationArchitecture = "duration_architecture"
        case durationTokenInitFrames = "duration_token_init_frames"
        case durationSpeakerFusion = "duration_speaker_fusion"
        case durationCaptionFusion = "duration_caption_fusion"
        case durationCaptionPooling = "duration_caption_pooling"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        textSpecialTokens = try c.decodeIfPresent([String].self, forKey: .textSpecialTokens) ?? []
        prefixPatchSize = try c.decodeIfPresent(Int.self, forKey: .prefixPatchSize) ?? 4
        prefixMlpRatio = try c.decodeIfPresent(Float.self, forKey: .prefixMlpRatio) ?? 2.6
        prefixLayers = try c.decodeIfPresent(Int.self, forKey: .prefixLayers) ?? 8
        prefixHeads = try c.decodeIfPresent(Int.self, forKey: .prefixHeads) ?? 12
        prefixDim = try c.decodeIfPresent(Int.self, forKey: .prefixDim)
        flowParameterization = try c.decodeIfPresent(String.self, forKey: .flowParameterization) ?? "rf_velocity"
        latentDim = try c.decodeIfPresent(Int.self, forKey: .latentDim) ?? 32
        latentPatchSize = try c.decodeIfPresent(Int.self, forKey: .latentPatchSize) ?? 1
        modelDim = try c.decodeIfPresent(Int.self, forKey: .modelDim) ?? 1280
        numLayers = try c.decodeIfPresent(Int.self, forKey: .numLayers) ?? 12
        numHeads = try c.decodeIfPresent(Int.self, forKey: .numHeads) ?? 20
        mlpRatio = try c.decodeIfPresent(Float.self, forKey: .mlpRatio) ?? 2.875
        textMlpRatio = try c.decodeIfPresent(Float.self, forKey: .textMlpRatio) ?? 2.6
        speakerMlpRatio = try c.decodeIfPresent(Float.self, forKey: .speakerMlpRatio) ?? 2.6
        textVocabSize = try c.decodeIfPresent(Int.self, forKey: .textVocabSize) ?? 99_574
        textTokenizerRepo = try c.decodeIfPresent(String.self, forKey: .textTokenizerRepo) ?? "llm-jp/llm-jp-3-150m"
        textAddBos = try c.decodeIfPresent(Bool.self, forKey: .textAddBos) ?? true
        textDim = try c.decodeIfPresent(Int.self, forKey: .textDim) ?? 512
        textLayers = try c.decodeIfPresent(Int.self, forKey: .textLayers) ?? 10
        textHeads = try c.decodeIfPresent(Int.self, forKey: .textHeads) ?? 8
        textEncoderType = try c.decodeIfPresent(String.self, forKey: .textEncoderType) ?? "scratch"
        textEncoderRevision = try c.decodeIfPresent(String.self, forKey: .textEncoderRevision)
        textEncoderConfig = try c.decodeIfPresent(IrodoriModernBertConfig.self, forKey: .textEncoderConfig)
        pretrainedProjectorType = try c.decodeIfPresent(String.self, forKey: .pretrainedProjectorType) ?? "linear"
        pretrainedProjectorHiddenRatio = try c.decodeIfPresent(Float.self, forKey: .pretrainedProjectorHiddenRatio) ?? 2.0
        pretrainedProjectorDropout = try c.decodeIfPresent(Float.self, forKey: .pretrainedProjectorDropout) ?? 0.0
        speakerDim = try c.decodeIfPresent(Int.self, forKey: .speakerDim) ?? 768
        speakerLayers = try c.decodeIfPresent(Int.self, forKey: .speakerLayers) ?? 8
        speakerHeads = try c.decodeIfPresent(Int.self, forKey: .speakerHeads) ?? 12
        speakerPatchSize = try c.decodeIfPresent(Int.self, forKey: .speakerPatchSize) ?? (prefixDim == nil ? 1 : 4)
        timestepEmbedDim = try c.decodeIfPresent(Int.self, forKey: .timestepEmbedDim) ?? 512
        adalnRank = try c.decodeIfPresent(Int.self, forKey: .adalnRank) ?? 192
        normEps = try c.decodeIfPresent(Float.self, forKey: .normEps) ?? 1e-5
        useCaptionCondition = try c.decodeIfPresent(Bool.self, forKey: .useCaptionCondition) ?? false
        useSpeakerCondition = try c.decodeIfPresent(Bool.self, forKey: .useSpeakerCondition)
        captionVocabSize = try c.decodeIfPresent(Int.self, forKey: .captionVocabSize)
        captionTokenizerRepo = try c.decodeIfPresent(String.self, forKey: .captionTokenizerRepo)
        captionAddBos = try c.decodeIfPresent(Bool.self, forKey: .captionAddBos)
        captionDim = try c.decodeIfPresent(Int.self, forKey: .captionDim)
        captionLayers = try c.decodeIfPresent(Int.self, forKey: .captionLayers)
        captionHeads = try c.decodeIfPresent(Int.self, forKey: .captionHeads)
        captionMlpRatio = try c.decodeIfPresent(Float.self, forKey: .captionMlpRatio)
        useDurationPredictor = try c.decodeIfPresent(Bool.self, forKey: .useDurationPredictor) ?? false
        durationAuxDim = try c.decodeIfPresent(Int.self, forKey: .durationAuxDim) ?? 14
        durationHiddenDim = try c.decodeIfPresent(Int.self, forKey: .durationHiddenDim) ?? 1024
        durationLayers = try c.decodeIfPresent(Int.self, forKey: .durationLayers) ?? 3
        durationDropout = try c.decodeIfPresent(Float.self, forKey: .durationDropout) ?? 0.1
        durationAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .durationAttentionHeads) ?? 8
        durationArchitecture = try c.decodeIfPresent(String.self, forKey: .durationArchitecture) ?? "token_sum_adarn_zero_no_aux"
        durationTokenInitFrames = try c.decodeIfPresent(Float.self, forKey: .durationTokenInitFrames) ?? 9.0
        durationSpeakerFusion = try c.decodeIfPresent(String.self, forKey: .durationSpeakerFusion) ?? "adarn_zero"
        durationCaptionFusion = try c.decodeIfPresent(String.self, forKey: .durationCaptionFusion) ?? "adarn_zero"
        durationCaptionPooling = try c.decodeIfPresent(String.self, forKey: .durationCaptionPooling) ?? "masked_mean"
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
    var cfgScaleVoice: Float = 3
    var numSteps: Int = 40
    var cfgScaleText: Float = 3.0
    var cfgScaleSpeaker: Float = 5.0
    var cfgScaleCaption: Float = 3.0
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
    /// Fallback for older checkpoints without duration prediction.
    var sequenceLength: Int = 750
    // Sway Sampling (v3)
    var tScheduleMode: String = "linear"
    var swayCoeff: Float = -1.0
    // Duration prediction (v3)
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
        case cfgScaleVoice = "cfg_scale_voice"
        case numSteps = "num_steps"
        case cfgScaleText = "cfg_scale_text"
        case cfgScaleSpeaker = "cfg_scale_speaker"
        case cfgScaleCaption = "cfg_scale_caption"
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
        case sequenceLength = "sequence_length"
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
        cfgScaleVoice = try c.decodeIfPresent(Float.self, forKey: .cfgScaleVoice) ?? 3
        numSteps = try c.decodeIfPresent(Int.self, forKey: .numSteps) ?? 40
        cfgScaleText = try c.decodeIfPresent(Float.self, forKey: .cfgScaleText) ?? 3.0
        cfgScaleSpeaker = try c.decodeIfPresent(Float.self, forKey: .cfgScaleSpeaker) ?? 5.0
        cfgScaleCaption = try c.decodeIfPresent(Float.self, forKey: .cfgScaleCaption) ?? 3.0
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
        sequenceLength = try c.decodeIfPresent(Int.self, forKey: .sequenceLength) ?? 750
        tScheduleMode = try c.decodeIfPresent(String.self, forKey: .tScheduleMode) ?? "linear"
        swayCoeff = try c.decodeIfPresent(Float.self, forKey: .swayCoeff) ?? -1.0
        durationScale = try c.decodeIfPresent(Float.self, forKey: .durationScale) ?? 1.0
        minSeconds = try c.decodeIfPresent(Float.self, forKey: .minSeconds) ?? 0.5
        maxSeconds = try c.decodeIfPresent(Float.self, forKey: .maxSeconds) ?? 30.0
    }
}

struct IrodoriTTSConfig: Codable, Sendable {
    var minFrames: Int = 25
    var maxPrefixFrames: Int = 1500
    var maxClipFrames: Int = 1500
    var maxStyleLength: Int = 256
    var maxVoiceLength: Int = 256
    var modelVersion: Int? = nil
    var modelType: String = "irodori_tts"
    var sampleRate: Int = 48_000
    var maxTextLength: Int = 256
    var maxCaptionLength: Int = 512
    var maxSpeakerLatentLength: Int = 6_400
    /// Cap on total reference audio duration. v4 checkpoints set 120 s (trained with up
    /// to 120 s of reference). When absent (v1–v3) only `maxSpeakerLatentLength` applies,
    /// as before; upstream Python would default to 30 s there.
    var refMaxSeconds: Float? = nil
    /// DACVAE hop_length = 2*8*10*12 = 1920 (48 kHz)
    var audioDownsampleFactor: Int = 1920
    var dacvaeRepo: String = "Aratako/Semantic-DACVAE-Japanese-32dim"
    var modelPath: String? = nil
    var dit: IrodoriDiTConfig = IrodoriDiTConfig()
    var sampler: IrodoriSamplerConfig = IrodoriSamplerConfig()

    init() {}

    enum CodingKeys: String, CodingKey {
        case minFrames = "min_frames"
        case maxPrefixFrames = "max_prefix_frames"
        case maxClipFrames = "max_clip_frames"
        case maxStyleLength = "max_style_length"
        case maxVoiceLength = "max_voice_length"
        case modelVersion = "model_version"
        case modelType = "model_type"
        case sampleRate = "sample_rate"
        case maxTextLength = "max_text_length"
        case maxCaptionLength = "max_caption_length"
        case maxSpeakerLatentLength = "max_speaker_latent_length"
        case refMaxSeconds = "ref_max_seconds"
        case audioDownsampleFactor = "audio_downsample_factor"
        case dacvaeRepo = "dacvae_repo"
        case modelPath = "model_path"
        case dit
        case sampler
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        minFrames = try c.decodeIfPresent(Int.self, forKey: .minFrames) ?? 25
        maxPrefixFrames = try c.decodeIfPresent(Int.self, forKey: .maxPrefixFrames) ?? 1500
        maxClipFrames = try c.decodeIfPresent(Int.self, forKey: .maxClipFrames) ?? 1500
        maxStyleLength = try c.decodeIfPresent(Int.self, forKey: .maxStyleLength) ?? 256
        maxVoiceLength = try c.decodeIfPresent(Int.self, forKey: .maxVoiceLength) ?? 256
        // Older converted repos can use a string version such as "4.1".
        modelVersion = try? c.decode(Int.self, forKey: .modelVersion)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "irodori_tts"
        sampleRate = try c.decodeIfPresent(Int.self, forKey: .sampleRate) ?? 48_000
        maxCaptionLength = try c.decodeIfPresent(Int.self, forKey: .maxCaptionLength) ?? 512
        maxSpeakerLatentLength = try c.decodeIfPresent(Int.self, forKey: .maxSpeakerLatentLength) ?? 6_400
        refMaxSeconds = try c.decodeIfPresent(Float.self, forKey: .refMaxSeconds)
        audioDownsampleFactor = try c.decodeIfPresent(Int.self, forKey: .audioDownsampleFactor) ?? 1920
        dacvaeRepo = try c.decodeIfPresent(String.self, forKey: .dacvaeRepo) ?? "Aratako/Semantic-DACVAE-Japanese-32dim"
        modelPath = try c.decodeIfPresent(String.self, forKey: .modelPath)
        dit = try c.decodeIfPresent(IrodoriDiTConfig.self, forKey: .dit) ?? IrodoriDiTConfig()
        sampler = try c.decodeIfPresent(IrodoriSamplerConfig.self, forKey: .sampler) ?? IrodoriSamplerConfig()
        let v5 = modelVersion == 5 || dit.prefixDim != nil
        maxTextLength = try c.decodeIfPresent(Int.self, forKey: .maxTextLength) ?? (v5 ? 1024 : 256)
        if v5 {
            // Both raw and converted v5 checkpoints omit these v4 switches.
            modelVersion = 5
            dit.textEncoderType = "pretrained"
            dit.pretrainedProjectorType = "residual_mlp"
            dit.useCaptionCondition = true
            dit.useSpeakerCondition = true
            refMaxSeconds = refMaxSeconds ?? 120
            sampler.sequenceLength = maxClipFrames
            let sc = try? c.nestedContainer(keyedBy: IrodoriSamplerConfig.CodingKeys.self, forKey: .sampler)
            if dit.useMeanflow, try sc?.decodeIfPresent(Int.self, forKey: .numSteps) == nil {
                sampler.numSteps = 4
            }
            if try sc?.decodeIfPresent(Float.self, forKey: .maxSeconds) == nil {
                sampler.maxSeconds = Float(maxClipFrames) * Float(audioDownsampleFactor) / Float(sampleRate)
            }
            try validateV5()
        }
    }

    private func validateV5() throws {
        guard sampleRate == 48_000, audioDownsampleFactor > 0, minFrames > 0, maxClipFrames >= minFrames,
              maxSpeakerLatentLength > 0, maxPrefixFrames > 0,
              max(maxClipFrames, maxPrefixFrames, maxSpeakerLatentLength) <= Int.max / audioDownsampleFactor else {
            throw IrodoriTTSError.generation("Invalid Irodori v5 audio settings")
        }
        guard sampler.numSteps > 0, sampler.minSeconds > 0, sampler.maxSeconds >= sampler.minSeconds,
              sampler.durationScale > 0, (sampler.speakerKvScale ?? 1) > 0, (sampler.speakerKvMaxLayers ?? 0) >= 0,
              (0...1).contains(sampler.speakerKvMinT ?? 0.9), sampler.tailWindowSize > 0,
              ["rf_velocity", "meanflow"].contains(dit.flowParameterization),
              ["independent", "alternating"].contains(sampler.cfgGuidanceMode),
              ["linear", "sway"].contains(sampler.tScheduleMode) else {
            throw IrodoriTTSError.generation("Invalid Irodori v5 sampler settings")
        }
        func validHeads(_ width: Int, _ heads: Int) -> Bool {
            width > 0 && heads > 0 && width % heads == 0 && (width / heads).isMultiple(of: 2)
        }
        guard let text = dit.textEncoderConfig, text.modelType == "modernbert",
              validHeads(text.hiddenSize, text.numAttentionHeads), text.numHiddenLayers > 0,
              validHeads(dit.modelDim, dit.numHeads), validHeads(dit.speakerDim, dit.speakerHeads),
              let prefixDim = dit.prefixDim, validHeads(prefixDim, dit.prefixHeads),
              maxVoiceLength > 0, maxStyleLength > 0, maxTextLength > 0, dit.textVocabSize > 0,
              dit.prefixPatchSize > 0, dit.speakerPatchSize > 0, dit.latentDim > 0, dit.latentPatchSize == 1,
              dit.prefixLayers >= 0, dit.numLayers > 0, dit.speakerLayers >= 0, dit.durationLayers >= 0,
              dit.timestepEmbedDim > 0, dit.timestepEmbedDim.isMultiple(of: 2) else {
            throw IrodoriTTSError.generation("Invalid Irodori v5 encoder or DiT configuration")
        }
    }
}

/// Configuration of the pretrained ModernBERT text encoder embedded in v4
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
