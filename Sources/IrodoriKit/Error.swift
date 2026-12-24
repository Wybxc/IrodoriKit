import Foundation

package enum IrodoriTTSError: Error, LocalizedError {
    case tokenizer(String)
    case weights(String)
    case generation(String)

    package var errorDescription: String? {
        switch self {
        case .tokenizer(let m): return "IrodoriTTS tokenizer error: \(m)"
        case .weights(let m): return "IrodoriTTS weights error: \(m)"
        case .generation(let m): return "IrodoriTTS generation error: \(m)"
        }
    }
}
