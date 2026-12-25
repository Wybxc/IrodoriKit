import Foundation
import MLX
import MLXNN
import Tokenizers

let annotation = try! NSRegularExpression(pattern: #"\[[^\[\]]*\]|<[^<>]*>"#)

func irodoriV5Normalize(_ input: String) -> String {
    var protected = input
    var marker = "\u{e000}"
    while input.contains(marker) { marker += "\u{e001}" }
    let matches = annotation.matches(in: input, range: NSRange(input.startIndex..., in: input))
    for (i, m) in matches.enumerated().reversed() {
        protected = (protected as NSString).replacingCharacters(in: m.range, with: "\(marker)\(i)\(marker)")
    }
    var result = irodoriNormalizeTextUpstream(protected, family: .v5)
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

struct IrodoriConditions {
    // Only the new transcript contributes to duration. The DiT attends to the
    // combined transcript when generating a continuation.
    let durationIDs: MLXArray
    let durationText: MLXArray
    let text: MLXArray
    let speaker: MLXArray?
    /// Shared DiT slot for raw v4 captions and labelled v5 Voice prompts.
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

    var contextLength: Int {
        [text, speaker, voice, style, prefix, plain].compactMap { $0?.dim(1) }.reduce(0, +)
    }

    // Keep both transcripts in the cache. Each CFG row selects one via its mask.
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
    let newText: [Int32]?
    let history: CodecFrames
    let plain: [Int32]?
    let voice: [Int32]?
    let style: [Int32]?
    let reference: CodecFrames?
    let interval: StageInterval

    func compatible(with first: Prepared) -> Bool {
        history.isEmpty && first.history.isEmpty && request.adapter == first.request.adapter && (plain == nil) == (first.plain == nil)
            && (reference != nil || request.embedding != nil) == (first.reference != nil || first.request.embedding != nil) && (voice == nil) == (first.voice == nil)
            && (style == nil) == (first.style == nil)
    }
}

/// CPU-only work, including the optional reference codec, may run ahead by one group.
actor Frontend {
    let tokenizers: LocalTokenizers
    let config: IrodoriTTSConfig
    let options: EngineOptions
    private var references: [String: [Float]] = [:]
    private var referenceEncoder: ReferenceEncoder?

    init(tokenizers: LocalTokenizers, config: IrodoriTTSConfig, options: EngineOptions) {
        self.tokenizers = tokenizers
        self.config = config
        self.options = options
    }

    private func reference(_ name: String, grouped: Bool) throws -> [Float] {
        guard let url = options.references[name], let encoder = options.referenceEncoder else {
            throw IrodoriTTSError.generation("Unknown reference alias")
        }
        guard let hash = options.fileDigests.digest(of: url) else {
            throw CocoaError(.fileReadNoSuchFile)
        }
        let digest = (grouped ? "full/" : "single/") + hash
        if references.count >= 64, references[digest] == nil { references.removeAll(keepingCapacity: true) }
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
        let values = try referenceEncoder.encode(url, config: config, grouped: grouped)
        cache?.save(values)
        references[digest] = values
        return values
    }

    private func history(_ source: AudioContinuation) throws -> CodecFrames {
        guard let url = options.references[source.audio], let folder = options.referenceEncoder else {
            throw IrodoriTTSError.generation("Missing continuation recording or encoder")
        }
        if referenceEncoder == nil { referenceEncoder = try ReferenceEncoder(folder: folder) }
        guard let referenceEncoder else { throw IrodoriTTSError.generation("Missing encoder") }
        let values = try referenceEncoder.encode(url, config: config, history: true)
        return try CodecFrames(values, spec: config.codec).suffix(min(config.maxPrefixFrames, config.maxClipFrames))
    }

    func prepare(_ request: SpeechRequest, part: String? = nil, anchor: CodecFrames? = nil,
                 following: SpeechHistory? = nil) throws -> Prepared {
        try Task.checkCancellation()
        let start = ProcessInfo.processInfo.systemUptime
        let cfg = config.dit
        let v4 = config.family == .v4
        let normalized = part ?? (v4 ? irodoriNormalizeTextUpstream(request.text, family: .v4) : irodoriV5Normalize(request.text))
        let target = normalized.irodoriPythonStripped()
        func ids(_ value: String, _ limit: Int, transcript: Bool = true) throws -> [Int32] {
            let tokenizer = transcript ? tokenizers.text : tokenizers.caption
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
                if transcript, let split = tokenizers.forcedIDs[piece] {
                    tokens += split
                } else if let index = cfg.textSpecialTokens.firstIndex(of: piece) {
                    tokens.append(Int32(cfg.textVocabSize + index))
                } else if let id = tokenizer.convertTokenToId(piece) ?? tokenizer.unknownTokenId {
                    tokens.append(Int32(id))
                } else {
                    throw IrodoriTTSError.tokenizer("Unknown token")
                }
            }
            if transcript && tokens.count > limit && request.canSplit {
                throw NeedsSplit(request: request, normalized: target)
            }
            guard !tokens.isEmpty, tokens.count <= limit else {
                throw IrodoriTTSError.tokenizer("Expected 1...\(limit) tokens, got \(tokens.count)")
            }
            return tokens
        }
        func caption(_ label: String, _ value: String?, _ limit: Int) throws -> [Int32]? {
            guard let value = value?.irodoriPythonStripped(), !value.isEmpty else { return nil }
            return try ids(label + value, limit, transcript: false)
        }
        try config.capabilities.validate(request)
        let original = following?.transcript ?? request.continuation.map { irodoriV5Normalize($0.originalText) } ?? ""
        let text = (original + normalized).irodoriPythonStripped()
        guard !target.isEmpty else { throw IrodoriTTSError.tokenizer("Empty transcript") }
        let stripped = annotation.stringByReplacingMatches(
            in: text, range: NSRange(text.startIndex..., in: text), withTemplate: "")
        let s = config.sampler
        let guideTags = !v4 && config.generator == .rf && (s.cfgScaleTag != s.cfgScaleText || s.cfgMinTTag > s.cfgMinT)
        let plain = guideTags && stripped != text && !stripped.irodoriPythonStripped().isEmpty
            ? try ids(stripped, config.maxTextLength) : nil
        let combined = try ids(text, config.maxTextLength)
        var reference = anchor
        if !request.recordings.isEmpty {
            var joined = [Float]()
            let capacity = config.referenceFrames * cfg.latentDim
            for name in request.recordings {
                try Task.checkCancellation()
                joined += try self.reference(name, grouped: request.recordings.count > 1).prefix(capacity - joined.count)
                if joined.count == capacity { break }
            }
            reference = try CodecFrames(joined, spec: config.codec)
        }
        if v4, let values = reference {
            let patch = cfg.speakerPatchSize
            guard values.count >= patch else { throw IrodoriTTSError.generation("Reference shorter than one speaker patch") }
            reference = values.prefix(values.count - values.count % patch)
        }
        return try Prepared(request: request, normalizedText: target, text: combined,
                            newText: request.continuation == nil && following == nil ? nil : ids(target, config.maxTextLength),
                            history: following?.frames ?? request.continuation.map(history) ?? CodecFrames([], spec: config.codec), plain: plain,
                            voice: v4 ? caption("", request.caption, config.maxCaptionLength)
                                      : caption("Voice: ", request.voiceDescription, config.maxVoiceLength),
                            style: caption("Style: ", request.style, config.maxStyleLength),
                            reference: reference, interval: StageInterval(from: start))
    }
}

extension IrodoriTTSModel {
    func conditionsFor(_ input: Prepared, speaker: MLXArray?) -> IrodoriConditions {
        func caption(_ value: [Int32]?, _ proj: IrodoriPretrainedConditionProjector, _ norm: EchoRMSNorm) -> MLXArray? {
            guard let value else { return nil }
            let backbone = model.pretrainedCaptionBackbone ?? model.pretrainedTextBackbone
            return norm(proj(backbone(MLXArray(value).reshaped(1, -1), mask: nil), mask: nil))
        }
        func encode(_ ids: MLXArray) -> MLXArray {
            let state = model.pretrainedTextBackbone(ids, mask: nil)
            return model.textNorm(model.textEncoder(state, mask: nil))
        }
        let tokens = MLXArray(input.text).reshaped(1, -1)
        let transcript = encode(tokens)
        let target = input.newText.map { MLXArray($0).reshaped(1, -1) }
        let plain = input.plain.map { encode(MLXArray($0).reshaped(1, -1)) }
        return IrodoriConditions(
            durationIDs: target ?? tokens, durationText: target.map(encode) ?? transcript, text: transcript, speaker: speaker,
            voice: caption(input.voice, model.captionEncoder, model.captionNorm),
            style: model.styleEncoder.flatMap { encoder in
                model.styleNorm.flatMap { caption(input.style, encoder, $0) }
            },
            plain: plain)
    }
}
