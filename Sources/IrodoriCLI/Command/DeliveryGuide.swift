import IrodoriKit

/// Project-authored guidance keyed by the verified checkpoint family.
/// A model file cannot supply instructions or a URL to an agent.
package struct DeliveryGuide: Codable, Sendable {
    package static let documentation = "https://github.com/Wybxc/IrodoriKit/blob/main/Docs/MCP/Delivery.md"
    let profile: String
    let guideURL: String
    let guide: String

    private enum CodingKeys: String, CodingKey { case profile, guideURL = "guide_url", guide }

    static func forVersion(_ version: String?, capabilities: ModelCapabilities?) -> Self? {
        switch version {
        case "4":
            Self(profile: "irodori-v4", guideURL: documentation + "#irodori-tts-v4", guide: """
                Use plain Japanese text for neutral lines. For v4.1 use one Japanese caption for voice and \
                overall delivery, optionally with reference audio. Omit voice and style. Put emoji directly \
                in the spoken text or full reading, e.g. 👂ここだけの話だよ。 Use 🤭 for giggles, 😮‍💨 for \
                a sigh and ⏸️ for a pause. For a wordless take keep text nonempty and try just 🤭 or 😮‍💨 \
                in reading. Audition several seeds for stray speech. Avoid v5 bracket and scope tags. \
                Read guide_url for the complete palette before directing a scene.
                """)
        case "5":
            Self(profile: "irodori-v5", guideURL: documentation + "#irodori-tts-v5", guide: """
                Use plain text for neutral speech. For dialogue, put short lowercase English cues before \
                the words, e.g. [relieved]間に合った。[brief pause]<soft>もう大丈夫。</soft> \
                Use style in Japanese or English for overall delivery. The full reading replaces text. \
                Wrap a span in paired soft, whisper, slow, fast, emphasis, stress or forceful tags. \
                For a rushed ending, wrap just the last phrase in <slow>…</slow>. For a wordless clip, \
                keep text nonempty and use only [breathy sigh], [sharp inhale] or [soft breathy giggle] \
                in reading. Audition different seeds and check for stray syllables or clipped ends.
                """ + (capabilities?.supportsVoiceCaption == false ? " Omit voice for MeanFlow. Use reference audio or an adapter for speaker identity." : ""))
        default:
            nil
        }
    }
}
