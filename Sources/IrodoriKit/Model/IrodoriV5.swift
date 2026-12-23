import Foundation
import MLX
import MLXNN
import Tokenizers

extension IrodoriTTSConfig {
    /// Aratako's original files carry two JSON strings in the safetensors header.
    static func fromV5Metadata(_ metadata: [String: String]) throws -> Self {
        guard let raw = metadata["config_json"], let encoder = metadata["text_encoder_config_json"],
              var dit = try JSONSerialization.jsonObject(with: Data(raw.utf8)) as? [String: Any],
              dit["prefix_dim"] != nil else {
            throw IrodoriTTSError.generation("Expected config.json or Irodori v5 safetensors metadata")
        }
        dit["text_encoder_config"] = try JSONSerialization.jsonObject(with: Data(encoder.utf8))
        var root = dit["sampling"] as? [String: Any] ?? [:]
        root["model_version"] = 5
        root["dit"] = dit
        root["max_text_length"] = dit["max_text_len"]
        root["max_voice_length"] = dit["max_voice_len"]
        root["max_style_length"] = dit["max_style_len"]
        return try JSONDecoder().decode(Self.self, from: JSONSerialization.data(withJSONObject: root))
    }
}

private let annotation = try! NSRegularExpression(pattern: #"\[[^\[\]]*\]|<[^<>]*>"#)

func irodoriV5Normalize(_ input: String) -> String {
    var protected = input
    var marker = "\u{e000}"
    while input.contains(marker) { marker += "\u{e001}" }
    let matches = annotation.matches(in: input, range: NSRange(input.startIndex..., in: input))
    for (i, m) in matches.enumerated().reversed() {
        protected = (protected as NSString).replacingCharacters(in: m.range, with: "\(marker)\(i)\(marker)")
    }
    var result = irodoriNormalizeTextUpstream(protected)
    for (i, m) in matches.enumerated() {
        result = result.replacingOccurrences(of: "\(marker)\(i)\(marker)", with: (input as NSString).substring(with: m.range))
    }
    return result
}

/// v5 retains the final partial patch. Only real frames count towards target positions.
func irodoriV5Patch(_ x: MLXArray, size: Int) -> MLXArray {
    let n = x.dim(1), d = x.dim(2)
    let pad = (size - n % size) % size
    let padded = pad == 0 ? x : concatenated([x, MLXArray.zeros([1, pad, d], dtype: x.dtype)], axis: 1)
    return padded.reshaped(1, -1, d * size)
}

struct IrodoriV5Conditions {
    // Only the new transcript contributes to duration. The DiT attends to the
    // combined transcript when generating a continuation.
    let durationIDs: MLXArray
    let durationText: MLXArray
    let text: MLXArray
    let speaker: MLXArray?
    let voice: MLXArray?
    let style: MLXArray?
    var prefix: MLXArray?
    var start = 0
    let plain: MLXArray?

    mutating func addPrefix(_ latent: MLXArray, model: IrodoriDiT) throws {
        guard let encoder = model.prefixEncoder, let norm = model.prefixNorm else {
            throw IrodoriTTSError.generation("Missing prefix encoder")
        }
        start = latent.dim(1)
        prefix = norm(encoder(irodoriV5Patch(latent, size: model.cfg.prefixPatchSize), mask: nil))
    }

    enum Branch: CaseIterable { case text, speaker, voice, style, prefix, plain }

    // Keep both transcripts in the context cache. Each CFG row selects just one
    // through its mask, including when removing the tags changes token count.
    func mask(dropping drop: Branch?) -> MLXArray {
        var flags = [Bool]()
        for (branch, state) in zip(Branch.allCases, [text, speaker, voice, style, prefix, plain]) {
            guard let state else { continue }
            let enabled = branch == .plain ? drop == .plain : branch != drop && !(branch == .text && drop == .plain)
            flags.append(contentsOf: repeatElement(enabled, count: state.dim(1)))
        }
        return MLXArray(flags).reshaped(1, -1)
    }

    func project(_ a: IrodoriJointAttention, patchSize: Int, speakerScale: Float?) throws -> IrodoriKVCache {
        var parts = [a.getKVCacheText(text)]
        if let speaker {
            let kv = try a.getKVCacheSpeaker(speaker)
            if let speakerScale {
                parts.append((kv.keys * speakerScale, kv.values * speakerScale))
            } else {
                parts.append(kv)
            }
        }
        if let voice { parts.append(try a.getKVCacheCaption(voice)) }
        func project(_ state: MLXArray, _ k: Linear?, _ v: Linear?) throws -> IrodoriKVCache {
            guard let k, let v else { throw IrodoriTTSError.generation("Missing v5 context projections") }
            let shape = [1, state.dim(1), a.numHeads, a.headDim]
            return (a.kNorm(k(state).reshaped(shape)), v(state).reshaped(shape))
        }
        if let style { parts.append(try project(style, a.wkStyle, a.wvStyle)) }
        if let prefix {
            let kv = try project(prefix, a.wkLatent, a.wvLatent)
            let freqs = echoTtsPrecomputeFreqsCis(dim: a.headDim, end: start)
            let positions = MLX.arange(0, start, step: patchSize, dtype: .int32)
            parts.append((a.applyRotaryHalf(kv.keys, freqsCis: (freqs.cos[positions], freqs.sin[positions])), kv.values))
        }
        if let plain { parts.append(a.getKVCacheText(plain)) }
        return (concatenated(parts.map(\.keys), axis: 1), concatenated(parts.map(\.values), axis: 1))
    }
}

struct Prepared: Sendable {
    let request: SpeechRequest
    let normalizedText: String
    let text: [Int32]
    let plain: [Int32]?
    let voice: [Int32]?
    let style: [Int32]?
    let reference: [Float]?
    let interval: StageInterval
}

/// CPU-only work, including the optional reference codec, may run ahead by one utterance.
actor Frontend {
    let tokenizer: any Tokenizers.Tokenizer
    let config: IrodoriTTSConfig
    let options: EngineOptions
    private var references: [String: [Float]] = [:]
    private var referenceEncoder: ReferenceEncoder?

    init(tokenizer: any Tokenizers.Tokenizer, config: IrodoriTTSConfig, options: EngineOptions) {
        self.tokenizer = tokenizer
        self.config = config
        self.options = options
    }

    private func reference(_ name: String) throws -> [Float] {
        guard let url = options.references[name], let encoder = options.referenceEncoder else {
            throw IrodoriTTSError.generation("Unknown reference alias")
        }
        guard let digest = options.voiceIdentity.digest(of: url) else {
            throw CocoaError(.fileReadNoSuchFile)
        }
        if let entry = references[digest] { return entry }
        let cache = options.referenceCache.map {
            ReferenceFeatures(directory: $0, digest: digest, encoder: encoder,
                              revision: options.referenceEncoderRevision, config: config)
        }
        if let values = cache?.read() {
            references[digest] = values
            return values
        }
        if referenceEncoder == nil { referenceEncoder = try ReferenceEncoder(folder: encoder) }
        guard let referenceEncoder else { throw IrodoriTTSError.generation("Missing reference encoder") }
        let values = try referenceEncoder.encode(url, config: config)
        cache?.save(values)
        references[digest] = values
        return values
    }

    func prepare(_ request: SpeechRequest) throws -> Prepared {
        try Task.checkCancellation()
        let start = ProcessInfo.processInfo.systemUptime
        let cfg = config.dit
        func ids(_ value: String, _ limit: Int) throws -> [Int32] {
            // UnigramTokenizer resolves only its base vocabulary. Scoped tags
            // are added tokens, with IDs specified by the checkpoint.
            var tokens: [Int32] = []
            if cfg.textAddBos {
                guard let bos = tokenizer.bosTokenId ?? tokenizer.convertTokenToId("<s>") else {
                    throw IrodoriTTSError.tokenizer("Missing BOS")
                }
                tokens.append(Int32(bos))
            }
            for piece in tokenizer.tokenize(text: value) {
                if let index = cfg.textSpecialTokens.firstIndex(of: piece) {
                    tokens.append(Int32(cfg.textVocabSize + index))
                } else if let id = tokenizer.convertTokenToId(piece) ?? tokenizer.unknownTokenId {
                    tokens.append(Int32(id))
                } else {
                    throw IrodoriTTSError.tokenizer("Unknown v5 token")
                }
            }
            guard !tokens.isEmpty, tokens.count <= limit else {
                throw IrodoriTTSError.tokenizer("Expected 1...\(limit) tokens, got \(tokens.count)")
            }
            return tokens
        }
        func caption(_ label: String, _ value: String?, _ limit: Int) throws -> [Int32]? {
            guard let value = value?.irodoriPythonStripped(), !value.isEmpty else { return nil }
            return try ids(label + value, limit)
        }
        let text = irodoriV5Normalize(request.text).irodoriPythonStripped()
        guard !text.isEmpty else { throw IrodoriTTSError.tokenizer("Empty v5 transcript") }
        let stripped = annotation.stringByReplacingMatches(
            in: text, range: NSRange(text.startIndex..., in: text), withTemplate: "")
        let s = config.sampler
        let guideTags = s.cfgScaleTag != s.cfgScaleText || s.cfgMinTTag > s.cfgMinT
        let plain = guideTags && stripped != text && !stripped.irodoriPythonStripped().isEmpty
            ? try ids(stripped, config.maxTextLength) : nil
        return try Prepared(request: request, normalizedText: text, text: ids(text, config.maxTextLength), plain: plain,
                            voice: caption("Voice: ", request.voice, config.maxVoiceLength),
                            style: caption("Style: ", request.style, config.maxStyleLength),
                            reference: request.reference.map(reference), interval: StageInterval(from: start))
    }
}

extension IrodoriTTSModel {
    func v5Conditions(_ input: Prepared) -> IrodoriV5Conditions {
        let cfg = config.dit
        func caption(_ value: [Int32]?, _ proj: IrodoriPretrainedConditionProjector, _ norm: EchoRMSNorm) -> MLXArray? {
            guard let value else { return nil }
            return norm(proj(model.pretrainedCaptionBackbone(MLXArray(value).reshaped(1, -1), mask: nil), mask: nil))
        }
        func encode(_ ids: MLXArray) -> MLXArray {
            let state = model.pretrainedTextBackbone(ids, mask: nil)
            return model.textNorm(model.textEncoder(state, mask: nil))
        }
        let tokens = MLXArray(input.text).reshaped(1, -1)
        let transcript = encode(tokens)
        let plain = input.plain.map { encode(MLXArray($0).reshaped(1, -1)) }
        let ref = input.reference.map { MLXArray($0).reshaped(1, -1, 32) }
        let speaker = ref.map {
            let x = model.speakerNorm(model.speakerEncoder(irodoriV5Patch($0, size: cfg.speakerPatchSize), mask: nil))
            return concatenated([x.mean(axis: 1, keepDims: true), x], axis: 1)
        }
        return IrodoriV5Conditions(
            durationIDs: tokens, durationText: transcript, text: transcript, speaker: speaker,
            voice: caption(input.voice, model.captionEncoder, model.captionNorm),
            style: caption(input.style, model.styleEncoder, model.styleNorm),
            plain: plain)
    }

    func sampleV5(
        _ c: IrodoriV5Conditions, frames: Int, seed: Int,
        initialNoise: MLXArray? = nil, sampler: IrodoriSamplerConfig? = nil
    ) throws -> MLXArray {
        typealias Branch = IrodoriV5Conditions.Branch
        let s = sampler ?? config.sampler
        let times = irodoriTSchedule(
            numSteps: s.numSteps, initScale: 0.999,
            mode: s.tScheduleMode, swayCoeff: s.swayCoeff)
        guard zip(times, times.dropFirst()).allSatisfy({ $0 > $1 }) else {
            throw IrodoriTTSError.generation("Expected a strictly decreasing flow schedule")
        }
        var scale = c.speaker == nil ? nil : s.speakerKvScale
        let useCache = s.contextKvCache || scale != nil
        var cache = [IrodoriKVCache]()
        var x = initialNoise ?? MLXRandom.normal(
            [1, frames, config.dit.latentDim], key: MLXRandom.key(UInt64(bitPattern: Int64(seed))))
        if let factor = s.truncationFactor { x = x * factor }
        var packs: [[Branch]: (MLXArray, [IrodoriKVCache])] = [:]
        // Keep the integrator and CFG in FP32. Only the DiT inputs follow
        // the checkpoint so matmul never promotes a full FP16 weight per step.
        let dtype = model.inProj.weight.dtype
        let modulation = model.modulation(Array(times.dropLast()))
        let positions = c.start..<(c.start + frames)
        let table = echoTtsPrecomputeFreqsCis(dim: model.headDim, end: positions.upperBound)
        let freqs = (cos: table.cos[positions], sin: table.sin[positions])
        var previous: MLXArray?
        for i in 0..<s.numSteps {
            try Task.checkCancellation()
            let t = times[i], dt = times[i + 1] - t
            var guidance: [(Branch, Float)] = []
            if t <= s.cfgMaxT {
                let text: Float = t >= s.cfgMinT ? max(0, s.cfgScaleText) : 0
                if text > 0 { guidance.append((.text, text)) }
                if c.speaker != nil && t >= s.cfgMinT { guidance.append((.speaker, s.cfgScaleSpeaker)) }
                if c.voice != nil && t >= s.cfgMinTVoice { guidance.append((.voice, s.cfgScaleVoice)) }
                if c.style != nil && t >= s.cfgMinTStyle { guidance.append((.style, s.cfgScaleStyle)) }
                if c.plain != nil {
                    let tag: Float = t >= max(s.cfgMinT, s.cfgMinTTag) ? s.cfgScaleTag : 0
                    if tag != text { guidance.append((.plain, tag - text)) }
                }
            }
            guidance.removeAll { $0.1 == 0 }
            if s.cfgGuidanceMode == "alternating" && !guidance.isEmpty {
                // The tag correction shares the text turn.
                let turns = [Branch.text, .speaker, .voice, .style].filter { branch in
                    guidance.contains { $0.0 == branch || (branch == .text && $0.0 == .plain) }
                }
                let active = turns[i % turns.count]
                guidance.removeAll { $0.0 != active && !(active == .text && $0.0 == .plain) }
            }
            let branches = guidance.map { $0.0 }
            let batch = branches.count + 1
            func repeatBatch(_ a: MLXArray) -> MLXArray {
                broadcast(a, to: [batch] + Array(a.shape.dropFirst()))
            }
            let mask: MLXArray
            let kv: [IrodoriKVCache]
            // Scale only the speaker projections in the requested early layers.
            // Rebuild once when guidance crosses the scale threshold.
            if scale != nil && t < (s.speakerKvMinT ?? 0.9) {
                scale = nil
                cache.removeAll()
                packs.removeAll()
            }
            if let pack = packs[branches] {
                (mask, kv) = pack
            } else {
                if cache.isEmpty || !useCache {
                    cache = try model.blocks.enumerated().map { layer, block in
                        try c.project(block.attention, patchSize: config.dit.prefixPatchSize,
                                      speakerScale: layer < (s.speakerKvMaxLayers ?? Int.max) ? scale : nil)
                    }
                }
                let contexts = concatenated([c.mask(dropping: nil)] + branches.map { c.mask(dropping: $0) }, axis: 0)
                mask = irodoriAttentionMask(contexts, frames: frames, dtype: dtype)
                kv = cache.map { (repeatBatch($0.keys.asType(dtype)), repeatBatch($0.values.asType(dtype))) }
                if useCache { packs[branches] = (mask, kv) }
            }
            let velocity = model.forwardWithConditions(
                xT: repeatBatch(x.asType(dtype)), step: i, modulation: modulation,
                freqs: freqs, mask: mask, kv: kv)
            let full = velocity[0..<1]
            var guided = full
            for (j, pair) in guidance.enumerated() {
                guided = guided + pair.1 * (full - velocity[(j + 1)..<(j + 2)])
            }
            if let k = s.rescaleK, let sigma = s.rescaleSigma {
                guided = irodoriTemporalScoreRescale(vPred: guided, xT: x, t: t, rescaleK: k, rescaleSigma: sigma)
            }
            x = x + guided * dt
            // Submit one step ahead so graph construction can overlap the
            // previous GPU pass. Never enqueue all 40 steps before waiting.
            if i + 1 == s.numSteps {
                eval(x)
            } else {
                asyncEval(x)
                if let previous { eval(previous) }
                previous = x
            }
        }
        return x
    }
}
