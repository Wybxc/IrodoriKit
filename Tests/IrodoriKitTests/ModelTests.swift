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
        weights[stem + "wk.lora_B.weight"] = MLXArray.ones([2, 1])
        #expect(throws: (any Error).self) { _ = try Adapter.merge(weights, config: config, base: base) }
    }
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
            #expect(mask.asArray(Float.self) == [0, 0, 0, -.infinity, 0, 0, -.infinity, 0])
        }
    }
}
