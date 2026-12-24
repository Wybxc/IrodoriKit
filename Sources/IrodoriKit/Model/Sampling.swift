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

/// Rows stay in request order. Each CFG branch repeats this entire set of
/// rows, including the masks for text padding and shorter latent sequences.
struct SamplingBatch {
    let rows: [IrodoriConditions]
    let lengths: [Int]
    let frames: Int
    let contextWidth: Int

    init(_ rows: [IrodoriConditions], lengths: [Int]) {
        self.rows = rows
        self.lengths = lengths
        frames = lengths.max()!
        contextWidth = rows.map { $0.contextLength }.max()!
    }

    private func join(_ values: [MLXArray], width: Int) -> MLXArray {
        if values.count == 1 { return values[0] }
        return concatenated(values.map { x in
            let gap = width - x.dim(1)
            if gap == 0 { return x }
            var shape = x.shape
            shape[1] = gap
            return concatenated([x, MLXArray.zeros(shape, dtype: x.dtype)], axis: 1)
        }, axis: 0)
    }

    func noise(seeds: [Int], channels: Int) -> MLXArray {
        // Draw *before* padding. Random values can depend on tensor shape.
        join(zip(lengths, seeds).map { length, seed in
            MLXRandom.normal([1, length, channels], key: MLXRandom.key(UInt64(bitPattern: Int64(seed))))
        }, width: frames)
    }

    func mask(branches: [IrodoriConditions.Branch] = [], dtype: DType) -> MLXArray {
        let drops: [IrodoriConditions.Branch?] = [nil] + branches.map { Optional($0) }
        let contexts = join(drops.flatMap { drop in rows.map { $0.mask(dropping: drop) } }, width: contextWidth)
        return irodoriAttentionMask(contexts, frames: frames, dtype: dtype,
                                    lengths: rows.count == 1 ? nil : drops.flatMap { _ in lengths })
    }

    func project(_ attention: IrodoriJointAttention, patchSize: Int,
                 speakerScale: Float?) throws -> IrodoriKVCache {
        let pairs = try rows.map { try $0.project(attention, patchSize: patchSize, speakerScale: speakerScale) }
        return (join(pairs.map(\.keys), width: contextWidth), join(pairs.map(\.values), width: contextWidth))
    }
}

/// PDD rounds conditioning times before embedding but integrates on the
/// original grid. MeanFlow embeds FP32 times and a positive interval.
struct DistilledSchedule {
    let times: [Float]
    let interval: Float?

    init(generator: GeneratorKind, steps: Int) {
        if generator == .meanflow {
            times = irodoriTSchedule(numSteps: steps, initScale: 1, mode: "linear", swayCoeff: 0)
            interval = 1 / Float(steps)
        } else {
            times = pddSchedule(steps: steps)
            interval = nil
        }
    }

    func conditioningTimes(dtype: DType) -> MLXArray {
        MLXArray(Array(times.dropLast())).asType(interval == nil ? dtype : .float32)
    }

    func integrate(noise: MLXArray, dtype: DType, predict: (MLXArray, Int) -> MLXArray) throws -> MLXArray {
        let channels = noise.dim(-1)
        var x = noise.asType(interval == nil ? .float32 : dtype)
        for i in 0..<(times.count - 1) {
            try Task.checkCancellation()
            let output = predict(x.asType(dtype), i)
            let first = i * channels
            let velocity = interval == nil ? output[0..., 0..., first..<(first + channels)] : output
            x = x + (times[i + 1] - times[i]) * velocity
        }
        return x.asType(dtype)
    }
}

extension IrodoriTTSModel {
    /// Guidance is distilled. Project the full context once and integrate
    /// without RF's branch expansion, speaker scaling or rescaling.
    func sampleDistilled(_ c: SamplingBatch, noise: MLXArray,
                         freqs: EchoTTSRotaryCache, execution: inout SamplingExecution) throws -> MLXArray {
        let grid = DistilledSchedule(generator: config.generator, steps: config.sampler.numSteps)
        let dtype = model.inProj.weight.dtype
        let modulation = model.modulation(grid.conditioningTimes(dtype: dtype), interval: grid.interval)
        let mask = c.mask(dtype: dtype)
        let kv = try model.blocks.map {
            let pair = try c.project($0.attention, patchSize: config.dit.prefixPatchSize, speakerScale: nil)
            return (keys: pair.keys.asType(dtype), values: pair.values.asType(dtype))
        }
        let latent = try grid.integrate(noise: noise, dtype: dtype) { x, i in
            execution.recordForward(rows: x.dim(0))
            return model.forwardWithConditions(
                xT: x, step: i, modulation: modulation, freqs: freqs, mask: mask, kv: kv)
        }
        eval(latent)
        return latent
    }

    func sampleLatents(_ group: SamplingBatch, seeds: [Int], execution: inout SamplingExecution) throws -> MLXArray {
        typealias Branch = IrodoriConditions.Branch
        let c = group.rows[0]
        let frames = group.frames
        let count = group.rows.count
        let s = config.sampler
        let noise = group.noise(seeds: seeds, channels: config.dit.latentDim)
        let positions = c.start..<(c.start + frames)
        let table = echoTtsPrecomputeFreqsCis(dim: model.headDim, end: positions.upperBound)
        let freqs = (cos: table.cos[positions], sin: table.sin[positions])
        if config.generator != .rf {
            return try sampleDistilled(group, noise: noise, freqs: freqs, execution: &execution)
        }
        let times = irodoriTSchedule(
            numSteps: s.numSteps, initScale: 0.999,
            mode: s.tScheduleMode, swayCoeff: s.swayCoeff)
        guard zip(times, times.dropFirst()).allSatisfy({ $0 > $1 }) else {
            throw IrodoriTTSError.generation("Expected a strictly decreasing flow schedule")
        }
        var scale = c.speaker == nil ? nil : s.speakerKvScale
        let useCache = s.contextKvCache || scale != nil
        var cache = [IrodoriKVCache]()
        var x = noise
        if let factor = s.truncationFactor { x = x * factor }
        var packs: [[Branch]: (MLXArray, [IrodoriKVCache])] = [:]
        // Keep the integrator and CFG in FP32. Only the DiT inputs follow
        // the checkpoint so matmul never promotes a full FP16 weight per step.
        let dtype = model.inProj.weight.dtype
        let modulation = model.modulation(MLXArray(Array(times.dropLast())))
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
                if batch == 1 { return a }
                if count == 1 { return broadcast(a, to: [batch] + Array(a.shape.dropFirst())) }
                return concatenated(Array(repeating: a, count: batch), axis: 0)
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
                        try group.project(block.attention, patchSize: config.dit.prefixPatchSize,
                                      speakerScale: layer < (s.speakerKvMaxLayers ?? Int.max) ? scale : nil)
                    }
                }
                mask = group.mask(branches: branches, dtype: dtype)
                kv = cache.map { (repeatBatch($0.keys.asType(dtype)), repeatBatch($0.values.asType(dtype))) }
                if useCache { packs[branches] = (mask, kv) }
            }
            let velocity = model.forwardWithConditions(
                xT: repeatBatch(x.asType(dtype)), step: i, modulation: modulation,
                freqs: freqs, mask: mask, kv: kv)
            execution.recordForward(rows: velocity.dim(0))
            let full = velocity[0..<count]
            var guided = full
            for (j, pair) in guidance.enumerated() {
                guided = guided + pair.1 * (full - velocity[((j + 1) * count)..<((j + 2) * count)])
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
