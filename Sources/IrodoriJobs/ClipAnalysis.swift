import Foundation
import IrodoriKit

/// Optional edit hints. Quiet windows are measured on the generated waveform.
/// Character rate is a text-length proxy, never a phoneme or word alignment.
struct ClipAnalysis: Codable, Sendable {
    struct QuietRange: Codable, Sendable {
        let start_frame, end_frame: Int
    }

    let characters_per_second: Double
    let quiet_ranges: [QuietRange]

    init(_ speech: Speech, text: String) {
        self.init(samples: speech.samples, sampleRate: speech.sampleRate, text: text)
    }

    init(samples: [Float], sampleRate: Int, text: String) {
        let width = max(1, sampleRate / 100)
        let threshold: Float = 0.0001 // -40 dBFS, mean square
        let minimum = sampleRate * 150 / 1000
        var quiet = [QuietRange]()
        var start: Int?
        for offset in stride(from: 0, to: samples.count, by: width) {
            let end = min(offset + width, samples.count)
            let power = samples[offset..<end].reduce(Float(0)) { $0 + $1 * $1 }
            if power < threshold * Float(end - offset) {
                if start == nil { start = offset }
            } else if let first = start {
                if offset - first >= minimum { quiet.append(.init(start_frame: first, end_frame: offset)) }
                start = nil
            }
        }
        if let first = start, samples.count - first >= minimum {
            quiet.append(.init(start_frame: first, end_frame: samples.count))
        }
        quiet_ranges = quiet
        let visible = text.replacingOccurrences(of: #"\[[^\[\]]*\]|<[^<>]*>"#, with: "", options: .regularExpression)
        let count = visible.filter { !$0.isWhitespace && !$0.isPunctuation }.count
        characters_per_second = Double(count) * Double(sampleRate) / Double(max(1, samples.count))
    }
}
