import AVFoundation
import Foundation
import MLX
import Testing
@testable import IrodoriKit

@Test func normalization() {
    #expect(irodoriNormalizeTextUpstream("「👂朝　だ;よ—！」", family: .v4) == "👂朝だよ!")
    #expect(irodoriV5Normalize("ｷﾞ...<slow>ＡＢＣ</slow>") == "ギ…<slow>ABC</slow>")
    #expect(irodoriV5Normalize("[ＡＢＣ]こんにちは！") == "[ＡＢＣ]こんにちは!")
    #expect("　\t朝　".irodoriPythonStripped() == "朝")
}

/// IDs from the v4 upstream tokenizer, including every fallback in its forced split table.
@Test(.enabled(if: ProcessInfo.processInfo.environment["IRODORI_V4_TOKENIZER"] != nil))
func v4Tokenizer() async throws {
    let path = try #require(ProcessInfo.processInfo.environment["IRODORI_V4_TOKENIZER"])
    let root = URL(fileURLWithPath: path)
    let dit = #"{"duration_architecture":"token_sum_dual_adarn_zero_no_aux","speaker_patch_size":4,"text_tokenizer_repo":"sbintuitions/modernbert-ja-310m"}"#
    let config = try IrodoriTTSConfig.fromMetadata(["config_json": dit, "text_encoder_config_json": "{}"])
    let front = Frontend(tokenizers: try loadTokenizers(root, config: config), config: config,
                         options: EngineOptions(model: root, codec: root))
    let cases: [(String, [Int32])] = [
        ("イベルメクチン", [1, 1676, 5096, 2691, 1382, 9585]),
        ("リハビリテーショ", [1, 16491, 33595, 15502]),
        ("プレゼンテーショ", [1, 20571, 33595, 15502]),
        ("🤭浦和レッズとフジテレビ。", [1, 255, 174, 179, 188, 25347, 35919, 1206, 317, 15497, 2676, 278])
    ]
    for (text, ids) in cases {
        let prepared = try await front.prepare(.init(text: text, caption: "落ち着いた女性。"))
        #expect(prepared.text == ids)
        #expect(prepared.voice == [1, 14494, 1377, 278])
    }
}

@Test func v4FamilyIsIndependentOfSampler() throws {
    let dit = #"{"duration_architecture":"token_sum_dual_adarn_zero_no_aux","speaker_patch_size":4,"max_text_len":256}"#
    var config = try IrodoriTTSConfig.fromMetadata(["config_json": dit, "text_encoder_config_json": "{}"])
    #expect(config.family == .v4 && config.maxTextLength == 256 && config.maxCaptionLength == 512)
    let v5 = IrodoriTTSConfig().profile.capabilities
    let next = SpeechRequest(text: "次", continuation: .init(audio: "a", originalText: "前"))
    try v5.validate(next)
    #expect(throws: IrodoriTTSError.self) { try config.capabilities.validate(next) }
    #expect(microBatchRanges([next, next], limit: 2).count == 2)
    #expect(v5.exclusiveInputs == [[.voice, .reference, .references, .embedding]])
    #expect(throws: IrodoriTTSError.self) {
        try config.capabilities.validate(.init(text: "朝", voice: .description("穏やかに")))
    }
    #expect(config.sampler.cfgMinTVoice == 0.5 && config.sampler.maxSeconds == 30)
    for generator in [GeneratorKind.rf, .pdd, .meanflow] {
        config.generator = generator
        try config.capabilities.validate(.init(text: "朝", caption: "穏やかに", voice: .recordings(["host"])))
        #expect(throws: IrodoriTTSError.self) {
            try config.capabilities.validate(.init(text: "朝", style: "穏やかに"))
        }
    }
    #expect(throws: IrodoriTTSError.self) {
        try IrodoriTTSConfig().capabilities.validate(.init(text: "朝", caption: "穏やかに"))
    }
}

@Test func weightKeys() {
    #expect(IrodoriTTSModel.moduleKey("blocks.3.attention.wk_voice.weight") == "model.blocks.3.attention.wkCaption.weight")
    #expect(IrodoriTTSModel.moduleKey("duration_predictor.null_speaker") == "model.durationPredictor.nullSpeaker")
    #expect(IrodoriTTSModel.moduleKey("module._orig_mod.model.in_proj.weight") == "model.inProj.weight")
}

@Test func pddHeadsAndSchedule() throws {
    for steps in [2, 4] {
        var config = IrodoriTTSConfig()
        let channels = steps * 32
        try IrodoriTTSModel.resolveGenerator(&config, input: [1280, 32], output: [channels, 1280], bias: [channels])
        #expect(config.generator == .pdd && config.sampler.numSteps == steps)
        let grid = pddSchedule(steps: steps)
        #expect(grid.count == steps + 1 && grid.first == 1 && grid.last == 0)
        #expect(abs(grid[steps / 2] - 0.70710677) < 1e-6)
        #expect(throws: IrodoriTTSError.self) {
            try IrodoriTTSModel.resolveGenerator(&config, input: [1280, 32], output: [channels, 1280], bias: [32])
        }
    }
}

@Test func meanFlowRequiresIntervalWeights() throws {
    let delta = Dictionary(uniqueKeysWithValues: [[1280, 512], [1280, 1280], [3840, 1280]].enumerated().map {
        (IrodoriTTSModel.moduleKey("delta_cond_module.\($0.offset * 2).weight"), $0.element)
    })
    var config = IrodoriTTSConfig()
    config.dit.flowParameterization = "meanflow"
    #expect(throws: IrodoriTTSError.self) {
        try IrodoriTTSModel.resolveGenerator(&config, input: [1280, 32], output: [32, 1280], bias: [32])
    }
    try IrodoriTTSModel.resolveGenerator(&config, input: [1280, 32], output: [32, 1280], bias: [32], delta: delta)
    #expect(config.generator == .meanflow && config.sampler.numSteps == 4)
    #expect(!config.capabilities.supportsVoice)
}

@Test func distilledSteps() throws {
    try Device.withDefaultDevice(.cpu) {
        let noise = MLXArray([Float(2)]).reshaped(1, 1, 1)
        // Each output head predicts its one-based index. Expected values use
        // the analytic cosine grid, independent of the sampler implementation.
        for expected: [Float] in [[2, 1.70710678, 0.29289322],
                                  [2, 1.92387953, 1.49033403, 0.51706398, -1.01366975]] {
            let steps = expected.count - 1
            let schedule = DistilledSchedule(generator: .pdd, steps: steps)
            for dtype: DType in [.float16, .float32] {
                #expect(schedule.conditioningTimes(dtype: dtype).dtype == dtype)
                let result = try schedule.integrate(noise: noise, dtype: dtype) { x, i in
                    #expect(x.dtype == dtype)
                    #expect(abs(x.item(Float.self) - expected[i]) < (dtype == .float16 ? 0.001 : 1e-6))
                    return MLXArray((1...steps).map(Float.init)).reshaped(1, 1, steps)
                }
                #expect(result.dtype == dtype)
                #expect(abs(result.item(Float.self) - expected[steps]) < (dtype == .float16 ? 0.001 : 1e-6))
            }
        }
        let mf = DistilledSchedule(generator: .meanflow, steps: 4)
        let times = mf.conditioningTimes(dtype: .float16)
        #expect(times.dtype == .float32 && mf.interval == 0.25)
        // Identity projections isolate cos/sin(1000 t) + cos/sin(250).
        let condition = IrodoriDiT.timeCondition(times, interval: mf.interval, size: 2, dtype: .float32,
                                                time: EchoSequential([]), delta: EchoSequential([]))
        let expected: [Float] = [0.8033674, -0.1436485, -0.4259947, -0.2254551,
                                 -0.6428610, -1.4382998, 0.4819766, -1.9410560]
        #expect(condition.shape == [4, 2])
        #expect(zip(condition.asArray(Float.self), expected).allSatisfy { abs($0 - $1) < 1e-5 })
        let result = try mf.integrate(noise: noise, dtype: .float16) { x, i in
            #expect(x.dtype == .float16 && x.item(Float.self) == 2 - Float(i) / 4)
            return MLXArray.ones([1, 1, 1])
        }
        #expect(result.dtype == .float16 && result.item(Float.self) == 1)
    }
}

@Test func peftValidationAndPrecision() throws {
    try Device.withDefaultDevice(.cpu) {
        let config = try JSONDecoder().decode(Adapter.Config.self, from:
            Data(#"{"r":1,"lora_alpha":2,"peft_type":"LORA","bias":"none"}"#.utf8))
        let key = "model.blocks.0.attention.wq.weight"
        let stem = "base_model.model.blocks.0.attention."
        var weights = [stem + "wq.lora_A.weight": MLXArray([Float(1), 2]).reshaped(1, 2)]
        let base = [key: MLXArray.ones([2, 2], dtype: .float16)]
        #expect(throws: (any Error).self) { _ = try Adapter.merge(weights, config: config, base: base) }
        weights[stem + "wq.lora_B.weight"] = MLXArray([Float(3), 4]).reshaped(2, 1)
        let patch = try Adapter.merge(weights, config: config, base: base)
        #expect(patch[key]?.dtype == .float16)
        #expect(patch[key]?.asArray(Float.self) == [7, 13, 9, 17])
        #expect(base[key]?.asArray(Float.self) == [1, 1, 1, 1])
        let named = [
            "model.blocks.0.attention.wq.lora_A.default.weight": weights[stem + "wq.lora_A.weight"]!,
            "model.blocks.0.attention.wq.lora_B.default.weight": weights[stem + "wq.lora_B.weight"]!,
            "model.duration_predictor.modules_to_save.default.null_speaker": MLXArray([Float(3)]),
        ]
        let headConfig = try JSONDecoder().decode(Adapter.Config.self, from:
            Data(#"{"r":1,"lora_alpha":2,"peft_type":"LORA","modules_to_save":["duration_predictor"]}"#.utf8))
        let head = "model.durationPredictor.nullSpeaker"
        let saved = try Adapter.merge(named, config: headConfig, base: [key: base[key]!, head: MLXArray.zeros([1])])
        #expect(saved[key]?.asArray(Float.self) == patch[key]?.asArray(Float.self))
        #expect(saved[head]?.asArray(Float.self) == [3])
        weights[stem + "wk.lora_B.weight"] = MLXArray.ones([2, 1])
        #expect(throws: (any Error).self) { _ = try Adapter.merge(weights, config: config, base: base) }
    }
}

@Test func upstreamEncoderVocabulary() throws {
    let config = """
        {"prefix_dim":768,"text_vocab_size":102400,"text_special_tokens":["<soft>","</soft>"]}
        """
    for count in [102400, 102402] {
        let parsed = try IrodoriTTSConfig.fromMetadata([
            "config_json": config, "text_encoder_config_json": #"{"vocab_size":\#(count)}"#,
        ])
        #expect(parsed.modelVersion == 5 && parsed.dit.textEncoderConfig?.vocabSize == 102402)
    }
    #expect(throws: IrodoriTTSError.self) {
        try IrodoriTTSConfig.fromMetadata([
            "config_json": #"{"prefix_dim":768,"model_version":"4.1"}"#,
            "text_encoder_config_json": #"{"vocab_size":102400}"#,
        ])
    }
    #expect(throws: IrodoriTTSError.self) { try IrodoriTTSConfig.fromMetadata(["config_json": config]) }
}

@Test func rejectUnsupportedLoRA() throws {
    for field in [#""use_dora":true"#, #""use_rslora":true"#, #""rank_pattern":{"wq":1}"#, #""bias":"all""#] {
        let json = #"{"r":2,"lora_alpha":4,"peft_type":"LORA","# + field + "}"
        let config = try JSONDecoder().decode(Adapter.Config.self, from: Data(json.utf8))
        #expect(throws: (any Error).self) { try config.validate() }
    }
}

@Test func attentionMaskBroadcastsAcrossFramesInCheckpointPrecision() {
    Device.withDefaultDevice(.cpu) {
        let context = MLXArray([true, false, false, true]).reshaped(2, 2)
        for dtype: DType in [.float16, .float32] {
            let mask = irodoriAttentionMask(context, frames: 2, dtype: dtype)
            #expect(mask.dtype == dtype)
            #expect(mask.shape == [2, 1, 1, 4])
            let padded = irodoriAttentionMask(context, frames: 2, dtype: dtype, lengths: [1, 2])
            #expect(padded.asArray(Float.self) == [0, -.infinity, 0, -.infinity, 0, 0, -.infinity, 0])
            #expect(mask.asArray(Float.self) == [0, 0, 0, -.infinity, 0, 0, -.infinity, 0])
        }
    }
}

@Test func directSpeakerState() throws {
    let file = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString + ".speaker.safetensors")
    defer { try? FileManager.default.removeItem(at: file) }
    let values: [Float] = [1, 2, 3, 4, 5, 6]
    try MLX.save(arrays: ["speaker_embedding": MLXArray(values).reshaped(2, 3)], url: file)
    let state = try speakerEmbedding(file, width: 3, dtype: .float16)
    #expect(state.shape == [1, 2, 3] && state.asArray(Float.self) == values)
    #expect(throws: IrodoriTTSError.self) { try speakerEmbedding(file, width: 4, dtype: .float32) }
    let capabilities = IrodoriTTSConfig().capabilities
    #expect(throws: IrodoriTTSError.self) {
        try capabilities.validate(.init(text: "声", voice: .recordings([])))
    }
}

@Test func splitProtectsDeliveryAndMakesProgress() throws {
    let span = "<slow>内緒。<soft>ゆっくり。</soft>次も。</slow>"
    #expect(try LongText.parts("前。" + span + "後。", scale: 20) == ["前。", span, "後。"])
    #expect(throws: IrodoriTTSError.self) { try LongText.parts(span, scale: 20) }
    let lines = ["今日は晴れ。", "[calm]「明日は雨だ!」と彼は言った。", span, "本当に?"]
    #expect(try LongText.parts(lines.joined(), scale: 7.5) == [lines[0], lines[1], span + lines[3]])
    #expect(try LongText.parts("Only 3.14. One more.", scale: 12) == ["Only 3.14.", "One more."])
    #expect(throws: IrodoriTTSError.self) {
        try LongText.parts(String(repeating: "話。", count: 513), scale: 100)
    }
}

@Test func codecCompatibilityAndReferenceDefaults() throws {
    let spec = AudioDecoder.standard.codec
    #expect(AudioDecoder.fast.codec == spec)
    #expect(spec.frames(samples: 1921) == 2)
    #expect(spec.outputSamples(1920, at: AudioDecoder.fast.sampleRate) == 960)
    let wrong = CodecSpec(id: CodecID(rawValue: "other"), family: .dacvae,
                          latentDimension: 32, sampleRate: 48000, hopLength: 1920)
    let history = SpeechHistory(transcript: "朝", frames: try CodecFrames([Float](repeating: 0, count: 32), spec: wrong))
    #expect(throws: IrodoriTTSError.self) { try spec.require(history.codecID) }
    let metadata = #"{"prefix_dim":768,"model_version":5}"#
    let config = try IrodoriTTSConfig.fromMetadata(["config_json": metadata, "text_encoder_config_json": "{}"])
    #expect(config.referenceFrames == 750 && config.capabilities.maxReferenceSeconds == 30)
    let other = #"{"prefix_dim":768,"model_version":5,"codec_id":"other"}"#
    #expect(throws: IrodoriTTSError.self) {
        try IrodoriTTSConfig.fromMetadata(["config_json": other, "text_encoder_config_json": "{}"])
    }
}

@Test func normalizationUsesTheRightRecordingWindow() throws {
    let url = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString + ".wav")
    defer { try? FileManager.default.removeItem(at: url) }
    let rate = 48_000
    let format = try #require(AVAudioFormat(standardFormatWithSampleRate: Double(rate), channels: 1))
    let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(rate)))
    buffer.frameLength = buffer.frameCapacity
    let channel = try #require(buffer.floatChannelData?[0])
    func record(first: Float, last: Float) throws {
        let file = try AVAudioFile(forWriting: url, settings: format.settings)
        for second in 0..<16 {
            let amplitude = second < 8 ? first : last
            for i in 0..<rate { channel[i] = amplitude * sin(Float(i % 48) * .pi / 24) }
            try file.write(from: buffer)
        }
    }
    var config = IrodoriTTSConfig()
    config.maxReferenceSeconds = 1
    config.maxPrefixFrames = 25
    try record(first: 0.01, last: 0.5)
    let single = try ReferenceEncoder.prepare(url, config: config)
    let group = try ReferenceEncoder.prepare(url, config: config, grouped: true)
    #expect(single.count == rate)
    #expect(single[12] > 0.15 && single[12] < 0.30)
    #expect(group.count < 8 * rate)
    #expect(group[12] > 0 && group[12] < 0.01)
    try record(first: 0.5, last: 0.01)
    let history = try ReferenceEncoder.prepare(url, config: config, history: true)
    #expect(history.count < 8 * rate)
    #expect(abs(history[history.count - 36] - group[12]) < 0.0001)
}
