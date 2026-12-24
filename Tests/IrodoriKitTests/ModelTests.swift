import Foundation
import MLX
import Testing
@testable import IrodoriKit

@Test func normalization() {
    #expect(irodoriV5Normalize("ｷﾞ...<slow>ＡＢＣ</slow>") == "ギ…<slow>ABC</slow>")
    #expect(irodoriV5Normalize("[ＡＢＣ]こんにちは！") == "[ＡＢＣ]こんにちは!")
    #expect("　\t朝　".irodoriPythonStripped() == "朝")
}

@Test func weightKeys() {
    #expect(IrodoriTTSModel.moduleKey("blocks.3.attention.wk_voice.weight") == "model.blocks.3.attention.wkCaption.weight")
    #expect(IrodoriTTSModel.moduleKey("duration_predictor.null_speaker") == "model.v5Duration.nullSpeaker")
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
    #expect(!config.generator.supportsVoiceDesign)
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
        let head = "model.v5Duration.nullSpeaker"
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
        let parsed = try IrodoriTTSConfig.fromV5Metadata([
            "config_json": config, "text_encoder_config_json": #"{"vocab_size":\#(count)}"#,
        ])
        #expect(parsed.modelVersion == 5 && parsed.dit.textEncoderConfig?.vocabSize == 102402)
    }
    #expect(throws: IrodoriTTSError.self) {
        try IrodoriTTSConfig.fromV5Metadata([
            "config_json": #"{"prefix_dim":768,"model_version":"4.1"}"#,
            "text_encoder_config_json": #"{"vocab_size":102400}"#,
        ])
    }
    #expect(throws: IrodoriTTSError.self) { try IrodoriTTSConfig.fromV5Metadata(["config_json": config]) }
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
