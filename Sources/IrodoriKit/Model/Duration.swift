import Foundation

extension IrodoriTTSModel {
    /// The target and the history share the training window. Manual lengths
    /// can end between codec frames, so keep a separate sample count.
    func targetLength(
        _ c: IrodoriConditions, input: Prepared
    ) throws -> (frames: Int, samples: Int) {
        let seconds = input.request.seconds
        let continuing = !input.history.isEmpty
        let hop = config.codec.hopLength
        let capacity = config.maxClipFrames - (continuing ? config.minFrames : 0)
        let s = config.sampler
        let maxSamples = Int(min(Float(capacity * hop), floor(s.maxSeconds * Float(sampleRate))))
        guard maxSamples > 0 else { throw IrodoriTTSError.generation("No room for the requested continuation") }
        let minSamples = min(s.minSeconds * Float(sampleRate), Float(maxSamples))
        if let seconds {
            guard seconds.isFinite, seconds > 0 else { throw IrodoriTTSError.generation("Invalid duration") }
            // Decimal durations such as 2.1 s can land just below a whole
            // sample in Float. Round the bounded target to the nearest sample.
            let requested = Double(seconds) * Double(sampleRate)
            let samples = max(1, Int(min(Double(maxSamples), max(Double(minSamples), requested)).rounded()))
            return (config.codec.frames(samples: samples), samples)
        }
        let estimate: Float
        switch model.durationPredictor {
        case let predictor as IrodoriV4Duration:
            estimate = predictor.frames(text: c.durationText, speaker: c.speaker, caption: c.voice)
        case let predictor as IrodoriV5Duration:
            estimate = predictor.frames(ids: c.durationIDs, text: c.durationText, speaker: c.speaker,
                                        voice: c.voice, style: c.style)
        default:
            throw IrodoriTTSError.generation("Provide seconds for a checkpoint without a duration predictor")
        }
        let predicted = estimate * s.durationScale
        guard predicted.isFinite else { throw IrodoriTTSError.generation("Non-finite duration") }
        let lower = max(1, Int(ceil(minSamples / Float(hop))))
        let upper = max(1, maxSamples / hop)
        if input.request.canSplit && predicted.rounded(.toNearestOrEven) > Float(upper) {
            throw NeedsSplit(request: input.request, normalized: input.normalizedText)
        }
        let frames = max(lower, Int(min(Float(upper), max(0, predicted.rounded(.toNearestOrEven)))))
        return (frames, min(frames * hop, maxSamples))
    }
}
