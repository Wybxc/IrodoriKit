import Foundation
import MLX

/// Temporal score rescaling from https://arxiv.org/pdf/2510.01184.
func irodoriTemporalScoreRescale(
    vPred: MLXArray, xT: MLXArray, t: Float, rescaleK: Float, rescaleSigma: Float
) -> MLXArray {
    if t >= 1.0 { return vPred }
    let oneMinusT = 1.0 - t
    let snr = (oneMinusT * oneMinusT) / (t * t)
    let sigmaSq = rescaleSigma * rescaleSigma
    let ratio = (snr * sigmaSq + 1.0) / (snr * sigmaSq / rescaleK + 1.0)
    return (ratio * (oneMinusT * vPred + xT) - xT) / oneMinusT
}

/// Build the t-schedule (length numSteps+1) including optional Sway Sampling (v3).
func irodoriTSchedule(numSteps: Int, initScale: Float, mode: String, swayCoeff: Float) -> [Float] {
    if mode.trimmingCharacters(in: .whitespaces).lowercased() == "sway" {
        var out = [Float]()
        out.reserveCapacity(numSteps + 1)
        for i in 0...numSteps {
            let u0 = Float(i) / Float(numSteps)
            var u = u0 + swayCoeff * (cos(0.5 * Float.pi * u0) + u0 - 1.0)
            u = min(max(u, 0.0), 1.0)
            out.append((1.0 - u) * initScale)
        }
        return out
    }
    // linear: linspace(1*initScale, 0, numSteps+1)
    var out = [Float]()
    out.reserveCapacity(numSteps + 1)
    for i in 0...numSteps {
        let frac = Float(i) / Float(numSteps)
        out.append(initScale * (1.0 - frac))
    }
    return out
}

func pddSchedule(steps: Int) -> [Float] {
    (0..<steps).map { Float(cos(Double($0) * .pi / Double(2 * steps))) } + [0]
}

extension IrodoriTTSModel {
    /// Guidance is distilled. Project the full context once and integrate
    /// without RF's branch expansion, speaker scaling or rescaling.
    func sampleDistilled(_ c: IrodoriV5Conditions, noise: MLXArray, frames: Int,
                         freqs: EchoTTSRotaryCache) throws -> MLXArray {
        let steps = config.sampler.numSteps
        let mf = config.generator == .meanflow
        let times = mf ? irodoriTSchedule(numSteps: steps, initScale: 1, mode: "linear", swayCoeff: 0)
                       : pddSchedule(steps: steps)
        let dtype = model.inProj.weight.dtype
        // PDD rounds the conditioning times to checkpoint precision before
        // the sinusoidal embedding. The integrator uses the unrounded grid.
        let t = MLXArray(Array(times.dropLast()))
        let modulation = model.modulation(mf ? t : t.asType(dtype), interval: mf ? 1 / Float(steps) : nil)
        let mask = irodoriAttentionMask(c.mask(dropping: nil), frames: frames, dtype: dtype)
        let kv = try model.blocks.map {
            let pair = try c.project($0.attention, patchSize: config.dit.prefixPatchSize, speakerScale: nil)
            return (keys: pair.keys.asType(dtype), values: pair.values.asType(dtype))
        }
        var x = noise.asType(mf ? dtype : .float32)
        for i in 0..<steps {
            try Task.checkCancellation()
            let output = model.forwardWithConditions(
                xT: x.asType(dtype), step: i, modulation: modulation, freqs: freqs, mask: mask, kv: kv)
            let first = i * config.dit.latentDim
            let velocity = mf ? output : output[0..., 0..., first..<(first + config.dit.latentDim)]
            x = x + (times[i + 1] - times[i]) * velocity
        }
        let latent = x.asType(dtype)
        eval(latent)
        return latent
    }
}
