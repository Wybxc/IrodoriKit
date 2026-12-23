import Foundation

/// An editor owns the choices. Resolve them without running inference,
/// duplicating WAVs, rewriting a recording or prescribing a timeline.
public struct Pick: Codable, Sendable {
    public let jobID, lineID, takeID: String

    public init(jobID: String, lineID: String, takeID: String) {
        self.jobID = jobID
        self.lineID = lineID
        self.takeID = takeID
    }

    private enum CodingKeys: String, CodingKey {
        case jobID = "job_id"
        case lineID = "line_id"
        case takeID = "take_id"
    }
}

public struct SelectedClip: Codable, Sendable {
    public let jobID, lineID, takeID: String
    public let index: Int
    public let path, metrics: String
    public let frames, sampleRate: Int
    public let seconds: Double

    private enum CodingKeys: String, CodingKey {
        case index, path, metrics, frames, seconds
        case jobID = "job_id"
        case lineID = "line_id"
        case takeID = "take_id"
        case sampleRate = "sample_rate"
    }
}

public func resolvePicks(_ picks: [Pick], output: URL) throws -> [SelectedClip] {
    var selected = Set<String>()
    var jobs = [String: (Int, [String: [String: JobEvent]])]()
    let root = output.appending(path: "jobs")
    return try picks.map { pick in
        guard selected.insert(pick.lineID).inserted else { throw JobIssue("Choose one take per line_id") }
        guard JobStore.isID(pick.jobID) else { throw JobIssue("Invalid job_id in picks") }
        let dir = root.appending(path: pick.jobID)
        if jobs[pick.jobID] == nil {
            let header = try JobJSON.read(JobHeader.self, dir.appending(path: "state.json"))
            let events = try JobStore.events(at: dir)
            var ready = [String: [String: JobEvent]]()
            for event in events where event.state == .ready {
                ready[event.lineID, default: [:]][event.takeID] = event
            }
            jobs[pick.jobID] = (header.status.sampleRate, ready)
        }
        guard let (sampleRate, ready) = jobs[pick.jobID],
              let clip = ready[pick.lineID]?[pick.takeID], let frames = clip.frames,
              let name = clip.file else {
            throw JobIssue("No ready recording for line \(pick.lineID), take \(pick.takeID) in that job")
        }
        let metrics = String(format: "metrics/%04d.json", clip.index)
        return SelectedClip(jobID: pick.jobID, lineID: pick.lineID, takeID: pick.takeID, index: clip.index,
                            path: dir.appending(path: name).path, metrics: dir.appending(path: metrics).path,
                            frames: frames, sampleRate: sampleRate, seconds: Double(frames) / Double(sampleRate))
    }
}
