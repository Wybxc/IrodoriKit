import Foundation
import MLX

/// Upstream overrides the complete speaker state, including any summary token.
func speakerEmbedding(_ file: URL, width: Int, dtype: DType) throws -> MLXArray {
    guard file.pathExtension == "safetensors",
          let tensor = try loadArrays(url: file)["speaker_embedding"],
          tensor.ndim == 2 || (tensor.ndim == 3 && tensor.dim(0) == 1),
          tensor.dim(-1) == width, tensor.dim(-2) > 0,
          [.float16, .bfloat16, .float32].contains(tensor.dtype) else {
        throw IrodoriTTSError.weights("Expected speaker_embedding with shape [tokens, \(width)] or [1, tokens, \(width)]")
    }
    let state = tensor.asType(dtype).reshaped(1, -1, width)
    guard state.asArray(Float.self).allSatisfy(\.isFinite) else {
        throw IrodoriTTSError.weights("Non-finite speaker embedding")
    }
    return state
}
