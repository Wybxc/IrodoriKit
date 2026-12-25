import Foundation

public enum TextSplit: String, Codable, Sendable {
    case auto, single
}

extension SpeechRequest {
    var canSplit: Bool { split != .single && seconds == nil && continuation == nil }
}

/// Signals only transcript or duration overflow. Never retry caption or asset errors by splitting.
struct NeedsSplit: Error {
    let request: SpeechRequest
    let normalized: String
}

/// Natural boundaries in normalized text. A scoped delivery span is indivisible.
enum LongText {
    static let maxChunks = 512
    private struct Cut {
        let count: Int
        let end: String.Index
        let rank: Int
    }

    static func parts(_ text: String, scale: Float) throws -> [String] {
        var cuts = [Cut]()
        var spoken = 0, scope = 0, quotes = 0, rank = 4
        var afterTag = false
        let tags = annotation.matches(in: text, range: NSRange(text.startIndex..., in: text))
        var ranges = tags.compactMap { Range($0.range, in: text) }.makeIterator()
        var tag = ranges.next()
        var i = text.startIndex
        while i < text.endIndex {
            let c = text[i]
            if let range = tag, i == range.lowerBound {
                i = range.upperBound
                tag = ranges.next()
                if c == "[" { afterTag = true; continue }
                scope = text[range].hasPrefix("</") ? max(0, scope - 1) : scope + 1
            } else {
                let previous = i
                i = text.index(after: i)
                if afterTag && c.isWhitespace { continue }
                if "「『（(【".contains(c) {
                    quotes += 1
                    continue
                } else if "\"'".contains(c), previous != text.startIndex,
                          text[text.index(before: previous)].isWhitespace, i < text.endIndex, !text[i].isWhitespace {
                    continue
                } else if "」』）)】\"'".contains(c) {
                    quotes = max(0, quotes - 1)
                } else if "。!?…\n".contains(c) || (c == "." && i < text.endIndex && text[i].isWhitespace) {
                    rank = quotes == 0 ? 0 : 1
                } else if "、,;:".contains(c) { rank = 2 }
                else if c.isWhitespace { rank = min(rank, 3) }
                else {
                    if !c.isPunctuation { spoken += 1 }
                    rank = 4
                }
            }
            afterTag = false
            if scope == 0 && spoken > 0 { cuts.append(Cut(count: spoken, end: i, rank: rank)) }
        }

        var limit = max(1, Int(100 / max(1, scale)))
        if spoken <= limit { limit = max(1, spoken / 2) }
        var parts = [String]()
        var start = text.startIndex
        var previous = 0, cursor = 0
        while spoken - previous > limit {
            try Task.checkCancellation()
            var best: Cut?
            while cursor < cuts.count && cuts[cursor].count <= previous + limit {
                let cut = cuts[cursor]
                if cut.count > previous && cut.rank <= (best?.rank ?? 4) { best = cut }
                cursor += 1
            }
            if best == nil && cursor < cuts.count { best = cuts[cursor] }
            guard let chosen = best, chosen.count < spoken else { break }
            parts.append(String(text[start..<chosen.end]).irodoriPythonStripped())
            guard parts.count < maxChunks else { throw tooLong }
            previous = chosen.count
            start = chosen.end
            while cursor > 0 && cuts[cursor - 1].end > start { cursor -= 1 }
        }
        guard !parts.isEmpty else {
            throw IrodoriTTSError.generation("Cannot split this span outside delivery tags. Shorten the text or tag.")
        }
        parts.append(String(text[start...]).irodoriPythonStripped())
        return parts
    }

    static var tooLong: IrodoriTTSError { .generation("More than 512 chunks. Submit shorter sections.") }
}

extension InferenceMetrics {
    static func joined(_ parts: [Self]) -> Self {
        var start = parts[0].prepare.start
        func total(_ key: KeyPath<Self, StageInterval>) -> StageInterval {
            let end = start + parts.reduce(0) { $0 + $1[keyPath: key].seconds }
            defer { start = end }
            return StageInterval(start: start, end: end)
        }
        return Self(prepare: total(\.prepare), adapter: total(\.adapter), encode: total(\.encode),
                    duration: total(\.duration), sample: total(\.sample), decode: total(\.decode),
                    frames: parts.reduce(0) { $0 + $1.frames }, precision: parts[0].precision, chunks: parts)
    }
}
