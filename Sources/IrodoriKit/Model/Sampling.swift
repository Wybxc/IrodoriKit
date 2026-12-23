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
