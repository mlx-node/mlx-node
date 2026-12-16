import Foundation
import Testing

@testable import PortatoKit

@Suite struct EngineHistoryTests {
  private static func live(
    _ second: Double, pid: Int = 1, output: JSON = 50, decode: Double = 0, prefill: Double = 0, waiting: Double = 0,
    turns: [JSON] = [], inFlight: Double = 0
  ) -> EngineLive {
    EngineLive([
      "now": .number(second * 1_000), "status": "running",
      "processes": [
        [
          "status": "running", "pid": .number(Double(pid)), "ts": .number(second * 1_000),
          "work": [
            "ms": [
              "decode": .number(decode), "prefill": .number(prefill), "waiting": .number(waiting), "prepare": 0,
              "running": 0, "loading": 0,
            ],
          ],
          "rates": ["outputTps": output], "turns": .array(turns),
          "models": [["name": "a", "inFlight": .number(inFlight)]],
        ],
      ],
    ])
  }

  private func history(_ readings: EngineLive...) -> EngineHistory {
    var history = EngineHistory()
    for reading in readings { history.add(reading) }
    return history
  }

  @Test func aMissingSpeedBreaksTheLineAndIsNotZero() {
    let points = history(Self.live(1), Self.live(2), Self.live(3, output: nil), Self.live(4), Self.live(40)).points
    #expect(points.map(\.output) == [50, 50, nil, 50, 50])
    #expect(points[0].run == points[1].run)
    #expect(points[3].run != points[1].run)
    #expect(points[4].run != points[3].run)
  }

  @Test func lanesAreTheGrowthOfTheCounters() throws {
    let steps = history(
      Self.live(1, decode: 5_000), Self.live(3, decode: 9_000, prefill: 1_000, waiting: 500)
    ).steps
    let step = try #require(steps.first)
    #expect(steps.count == 1)
    #expect(step.decode == 2 && step.prefill == 0.5 && step.waiting == 0.25 && step.other == 0)
    #expect(step.to.timeIntervalSince(step.from) == 2)
  }

  @Test func noStepAcrossARestartAGapOrTheSameWrite() {
    #expect(history(Self.live(1, decode: 10), Self.live(2, pid: 2, decode: 20)).steps.isEmpty)
    #expect(history(Self.live(1, decode: 10), Self.live(2, decode: 5)).steps.isEmpty)
    #expect(history(Self.live(1, decode: 10), Self.live(22, decode: 20)).steps.isEmpty)
    #expect(history(Self.live(1, decode: 10), Self.live(1, decode: 20)).steps.isEmpty)
  }

  @Test func onlyTheLastTwoMinutesStay() {
    var history = EngineHistory()
    for second in 0...300 { history.add(Self.live(Double(second), decode: Double(second) * 1_000)) }
    #expect(history.points.count == 121 && history.steps.count == 121)
    #expect(Set(history.points.map(\.run)).count == 1)
    history.add(Self.live(10))
    #expect(history.points.count == 1 && history.steps.isEmpty)
  }

  @Test func lanesOfThisMomentCountWorkWithoutATurn() {
    let turns: [JSON] = ["decode", "prefill", "slot", "prepare"].map { ["traceId": $0, "phase": $0] }
    let lanes = Self.live(1, turns: turns, inFlight: 5).lanes
    #expect(lanes.decode == 1 && lanes.prefill == 1 && lanes.waiting == 1 && lanes.other == 2 && lanes.total == 5)
  }
}
