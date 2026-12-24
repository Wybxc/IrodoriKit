import Foundation
import MLX
import MLXNN

typealias EchoTTSRotaryCache = (cos: MLXArray, sin: MLXArray)

private func echoTtsCallUnary(_ layer: Module, _ x: MLXArray) -> MLXArray {
    (layer as! UnaryLayer).callAsFunction(x)
}

func echoTtsPrecomputeFreqsCis(dim: Int, end: Int, theta: Float = 10_000) -> EchoTTSRotaryCache {
    let indices = MLX.arange(0, dim, step: 2, dtype: .float32) / Float(dim)
    let freqs = 1 / MLX.pow(MLXArray(theta), indices)
    let positions = MLX.arange(end, dtype: .float32)
    let angles = MLX.outer(positions, freqs)
    return (MLX.cos(angles), MLX.sin(angles))
}

func echoTtsApplyRotaryEmb(_ x: MLXArray, freqsCis: EchoTTSRotaryCache) -> MLXArray {
    let xEven = x[0..., 0..., 0..., .stride(by: 2)]
    let xOdd = x[0..., 0..., 0..., .stride(from: 1, by: 2)]
    let cos = freqsCis.cos.expandedDimensions(axes: [0, 2])
    let sin = freqsCis.sin.expandedDimensions(axes: [0, 2])

    let rotatedEven = xEven * cos - xOdd * sin
    let rotatedOdd = xOdd * cos + xEven * sin
    return MLX.stacked([rotatedEven, rotatedOdd], axis: -1).reshaped(x.shape)
}

func echoTtsTimestepEmbedding(_ timestep: MLXArray, embedSize: Int) -> MLXArray {
    precondition(embedSize % 2 == 0, "embedSize must be even")
    let half = embedSize / 2
    let base = log(MLXArray(10_000, dtype: .float32))
    let exponent = MLX.arange(half, dtype: .float32) / Float(half)
    let freqs = 1_000 * MLX.exp(-base * exponent)
    let args = timestep.expandedDimensions(axis: -1) * freqs.expandedDimensions(axis: 0)
    return MLX.concatenated([MLX.cos(args), MLX.sin(args)], axis: -1).asType(timestep.dtype)
}

private func echoTtsBoolToAdditiveMask(_ mask: MLXArray) -> MLXArray {
    let zero = MLXArray.zeros(mask.shape, dtype: .float32)
    let negInf = MLXArray.full(mask.shape, values: MLXArray(-1e9), dtype: .float32)
    return MLX.where(mask, zero, negInf).expandedDimensions(axis: 1)
}

private func echoTtsMakeCausalMask(_ length: Int) -> MLXArray {
    let row = MLX.arange(length).expandedDimensions(axis: 1)
    let col = MLX.arange(length).expandedDimensions(axis: 0)
    return row .>= col
}

final class EchoSequential: Module, UnaryLayer {
    @ModuleInfo(key: "layers") var layers: [Module]

    init(_ layers: [Module]) {
        self._layers = ModuleInfo(wrappedValue: layers)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var hidden = x
        for layer in layers {
            hidden = echoTtsCallUnary(layer, hidden)
        }
        return hidden
    }
}

// Compile only pure tensor operations. Weights and row-specific modulation
// stay explicit inputs so switching a PEFT adapter cannot reuse stale values.
private let fusedSwiGLU: @Sendable (MLXArray, MLXArray) -> MLXArray =
    compile(shapeless: true) { x, gate in (x * sigmoid(x)) * gate }

private let fusedHeadNorm: @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray =
    compile(shapeless: true) { x, weight, epsilon in
        let f = x.asType(.float32)
        let normalized = f * rsqrt(mean(f * f, axis: -1, keepDims: true) + epsilon)
        return (normalized * weight).asType(x.dtype)
    }

final class EchoLowRankAdaLN: Module {
    let eps: Float

    @ModuleInfo(key: "shift_down") var shiftDown: Linear
    @ModuleInfo(key: "scale_down") var scaleDown: Linear
    @ModuleInfo(key: "gate_down") var gateDown: Linear
    @ModuleInfo(key: "shift_up") var shiftUp: Linear
    @ModuleInfo(key: "scale_up") var scaleUp: Linear
    @ModuleInfo(key: "gate_up") var gateUp: Linear

    init(modelSize: Int, rank: Int, eps: Float) {
        self.eps = eps
        self._shiftDown = ModuleInfo(wrappedValue: Linear(modelSize, rank, bias: false))
        self._scaleDown = ModuleInfo(wrappedValue: Linear(modelSize, rank, bias: false))
        self._gateDown = ModuleInfo(wrappedValue: Linear(modelSize, rank, bias: false))
        self._shiftUp = ModuleInfo(wrappedValue: Linear(rank, modelSize, bias: true))
        self._scaleUp = ModuleInfo(wrappedValue: Linear(rank, modelSize, bias: true))
        self._gateUp = ModuleInfo(wrappedValue: Linear(rank, modelSize, bias: true))
    }

    struct Modulation {
        let shift, scale, gate: MLXArray
    }

    /// All flow timesteps at once. Each row is shared by every CFG branch.
    func modulation(_ parts: [MLXArray]) -> Modulation {
        let shift = shiftUp(shiftDown(silu(parts[0]))) + parts[0]
        let scale = scaleUp(scaleDown(silu(parts[1]))) + parts[1]
        let gate = tanh(gateUp(gateDown(silu(parts[2]))) + parts[2])
        return Modulation(shift: shift, scale: scale + 1, gate: gate)
    }

    func callAsFunction(_ x: MLXArray, _ modulation: Modulation, step: Int) -> (MLXArray, MLXArray) {
        let scaled = MLXFast.rmsNorm(x.asType(.float32), weight: modulation.scale[step].asType(.float32), eps: eps)
        let output = scaled + modulation.shift[step]
        return (output.asType(x.dtype), modulation.gate[step])
    }
}

final class EchoRMSNorm: Module {
    let eps: Float
    @ModuleInfo(key: "weight") var weight: MLXArray

    init(shape: [Int], eps: Float) {
        self.eps = eps
        self._weight = ModuleInfo(wrappedValue: MLXArray.ones(shape))
    }

    convenience init(dimensions: Int, eps: Float) {
        self.init(shape: [dimensions], eps: eps)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        if weight.ndim == 1 {
            return MLXFast.rmsNorm(x, weight: weight, eps: eps).asType(x.dtype)
        }
        return fusedHeadNorm(x, weight, MLXArray(eps))
    }
}

final class EchoSelfAttention: Module {
    let numHeads: Int
    let headDim: Int
    let isCausal: Bool
    let scale: Float

    @ModuleInfo(key: "wq") var wq: Linear
    @ModuleInfo(key: "wk") var wk: Linear
    @ModuleInfo(key: "wv") var wv: Linear
    @ModuleInfo(key: "wo") var wo: Linear
    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "q_norm") var qNorm: EchoRMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: EchoRMSNorm

    init(modelSize: Int, numHeads: Int, isCausal: Bool, normEps: Float) {
        precondition(modelSize % numHeads == 0, "modelSize must be divisible by numHeads")

        self.numHeads = numHeads
        self.headDim = modelSize / numHeads
        self.isCausal = isCausal
        self.scale = 1 / sqrt(Float(self.headDim))

        self._wq = ModuleInfo(wrappedValue: Linear(modelSize, modelSize, bias: false))
        self._wk = ModuleInfo(wrappedValue: Linear(modelSize, modelSize, bias: false))
        self._wv = ModuleInfo(wrappedValue: Linear(modelSize, modelSize, bias: false))
        self._wo = ModuleInfo(wrappedValue: Linear(modelSize, modelSize, bias: false))
        self._gate = ModuleInfo(wrappedValue: Linear(modelSize, modelSize, bias: false))
        self._qNorm = ModuleInfo(wrappedValue: EchoRMSNorm(shape: [numHeads, self.headDim], eps: normEps))
        self._kNorm = ModuleInfo(wrappedValue: EchoRMSNorm(shape: [numHeads, self.headDim], eps: normEps))
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray?, freqsCis: EchoTTSRotaryCache) -> MLXArray {
        let batch = x.shape[0]
        let seqLen = x.shape[1]

        var q = wq(x).reshaped([batch, seqLen, numHeads, headDim])
        var k = wk(x).reshaped([batch, seqLen, numHeads, headDim])
        let v = wv(x).reshaped([batch, seqLen, numHeads, headDim])
        let gateValues = gate(x)

        q = qNorm(q)
        k = kNorm(k)

        let slicedFreqs = (cos: freqsCis.cos[0..<seqLen], sin: freqsCis.sin[0..<seqLen])
        q = echoTtsApplyRotaryEmb(q, freqsCis: slicedFreqs)
        k = echoTtsApplyRotaryEmb(k, freqsCis: slicedFreqs)

        var maskBool: MLXArray?
        if let mask {
            maskBool = MLX.broadcast(mask.expandedDimensions(axis: 1), to: [batch, seqLen, seqLen])
        }
        if isCausal {
            let causal = MLX.broadcast(
                echoTtsMakeCausalMask(seqLen).expandedDimensions(axis: 0),
                to: [batch, seqLen, seqLen]
            )
            maskBool = maskBool == nil ? causal : (maskBool! .&& causal)
        }

        let attentionMask = maskBool.map(echoTtsBoolToAdditiveMask)
        let output = MLXFast.scaledDotProductAttention(
            queries: q.transposed(0, 2, 1, 3),
            keys: k.transposed(0, 2, 1, 3),
            values: v.transposed(0, 2, 1, 3),
            scale: scale,
            mask: attentionMask
        )
        let merged = output.transposed(0, 2, 1, 3).reshaped([batch, seqLen, numHeads * headDim])
        return wo(merged * sigmoid(gateValues))
    }
}

final class EchoMLP: Module, UnaryLayer {
    @ModuleInfo(key: "w1") var w1: Linear
    @ModuleInfo(key: "w3") var w3: Linear
    @ModuleInfo(key: "w2") var w2: Linear

    init(modelSize: Int, intermediateSize: Int) {
        self._w1 = ModuleInfo(wrappedValue: Linear(modelSize, intermediateSize, bias: false))
        self._w3 = ModuleInfo(wrappedValue: Linear(modelSize, intermediateSize, bias: false))
        self._w2 = ModuleInfo(wrappedValue: Linear(intermediateSize, modelSize, bias: false))
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        w2(fusedSwiGLU(w1(x), w3(x)))
    }
}

final class EchoEncoderTransformerBlock: Module {
    @ModuleInfo(key: "attention") var attention: EchoSelfAttention
    @ModuleInfo(key: "mlp") var mlp: EchoMLP
    @ModuleInfo(key: "attention_norm") var attentionNorm: EchoRMSNorm
    @ModuleInfo(key: "mlp_norm") var mlpNorm: EchoRMSNorm

    init(
        modelSize: Int,
        numHeads: Int,
        intermediateSize: Int,
        isCausal: Bool,
        normEps: Float
    ) {
        self._attention = ModuleInfo(wrappedValue: EchoSelfAttention(
            modelSize: modelSize,
            numHeads: numHeads,
            isCausal: isCausal,
            normEps: normEps
        ))
        self._mlp = ModuleInfo(wrappedValue: EchoMLP(modelSize: modelSize, intermediateSize: intermediateSize))
        self._attentionNorm = ModuleInfo(wrappedValue: EchoRMSNorm(dimensions: modelSize, eps: normEps))
        self._mlpNorm = ModuleInfo(wrappedValue: EchoRMSNorm(dimensions: modelSize, eps: normEps))
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray?, freqsCis: EchoTTSRotaryCache) -> MLXArray {
        let attended = attention(attentionNorm(x), mask: mask, freqsCis: freqsCis)
        let withAttention = x + attended
        return withAttention + mlp(mlpNorm(withAttention))
    }
}
