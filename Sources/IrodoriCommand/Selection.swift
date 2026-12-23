import Foundation

/// An editor owns the choices. Resolve them without running inference,
/// duplicating WAVs, rewriting a recording or prescribing a timeline.
package struct Pick: Codable, Sendable {
    package let job_id, line_id, take_id: String
}

package struct SelectedClip: Codable, Sendable {
    package let job_id, line_id, take_id: String
    package let index: Int
    package let path, metrics: String
    package let frames, sample_rate: Int
    package let seconds: Double
}

package func resolvePicks(_ picks: [Pick], output: URL) throws -> [SelectedClip] {
    var selected = Set<String>()
    var jobs = [String: (Int, [String: [String: JobEvent]])]()
    let root = output.appending(path: "jobs")
    return try picks.map { pick in
        guard selected.insert(pick.line_id).inserted else { throw Usage("Choose one take per line_id") }
        guard JobStore.isID(pick.job_id) else { throw Usage("Invalid job_id in picks") }
        let dir = root.appending(path: pick.job_id)
        if jobs[pick.job_id] == nil {
            let header = try JobJSON.read(JobHeader.self, dir.appending(path: "state.json"))
            let events = try JobStore.events(at: dir)
            var ready = [String: [String: JobEvent]]()
            for event in events where event.state == .ready {
                ready[event.line_id, default: [:]][event.take_id] = event
            }
            jobs[pick.job_id] = (header.status.sample_rate, ready)
        }
        guard let (sampleRate, ready) = jobs[pick.job_id],
              let clip = ready[pick.line_id]?[pick.take_id], let frames = clip.frames,
              let name = clip.file else {
            throw Usage("No ready recording for line \(pick.line_id), take \(pick.take_id) in that job")
        }
        let metrics = String(format: "metrics/%04d.json", clip.index)
        return SelectedClip(job_id: pick.job_id, line_id: pick.line_id, take_id: pick.take_id, index: clip.index,
                            path: dir.appending(path: name).path, metrics: dir.appending(path: metrics).path,
                            frames: frames, sample_rate: sampleRate, seconds: Double(frames) / Double(sampleRate))
    }
}
