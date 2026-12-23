import IrodoriCommand
import Testing
@testable import IrodoriKit

@Test func automaticSchedule() {
    #expect(BatchMode.auto.resolved(for: .standard, count: 0) == .serial)
    #expect(BatchMode.auto.resolved(for: .standard, count: 1) == .serial)
    #expect(BatchMode.auto.resolved(for: .standard, count: 2) == .pipeline)
    #expect(BatchMode.auto.resolved(for: .standard, count: 32) == .pipeline)
    for count in [1, 2, 32] {
        #expect(BatchMode.auto.resolved(for: .fast, count: count) == .serial)
    }
}

@Test func explicitScheduleTakesPrecedence() {
    for decoder in [AudioDecoder.standard, .fast] {
        for count in [1, 2, 32] {
            #expect(BatchMode.serial.resolved(for: decoder, count: count) == .serial)
            #expect(BatchMode.pipeline.resolved(for: decoder, count: count) == .pipeline)
        }
    }
}

@Test func commandSchedule() throws {
    #expect(try Options([]).mode == .auto)
    for mode in [BatchMode.auto, .serial, .pipeline] {
        #expect(try Options(["--mode", mode.rawValue]).mode == mode)
    }
    #expect(throws: Usage.self) { try Options(["--mode", "unknown"]) }
}
