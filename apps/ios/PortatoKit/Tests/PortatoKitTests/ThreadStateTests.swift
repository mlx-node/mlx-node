import Foundation
import Testing

@testable import PortatoKit

@Suite struct ThreadStateTests {
  private static func conversation(_ title: String = "New") -> JSON {
    [
      "id": "c1", "mode": "work", "title": .string(title), "cwd": "/work", "noFolder": false, "modelId": "qwen",
      "createdAt": 1000, "updatedAt": 2000, "permissionMode": "ask", "turns": 1,
    ]
  }

  private static func sync(seq: Int = 7, _ more: [String: JSON] = [:]) -> JSON {
    var event: [String: JSON] = [
      "type": "sync", "seq": .number(Double(seq)), "conversation": conversation(),
      "entries": [["kind": "user", "ts": 1000, "text": "Run the tests"]], "turns": [], "turn": nil,
      "interactions": [], "notices": [], "transcriptError": nil, "permissionMarks": [], "runs": [], "live": [:],
    ]
    event.merge(more) { $1 }
    return .object(event)
  }

  /// The macros of swift-testing cannot call a mutating method.
  private func applied(_ event: JSON, _ state: inout ThreadState) -> Bool { state.apply(event) }

  /// A state after `sync` and then `events`, which get the next numbers.
  private func state(from sync: JSON = sync(), _ events: [[String: JSON]]) -> ThreadState {
    var state = ThreadState()
    #expect(applied(sync, &state))
    var seq = sync.seq.int ?? 0
    for var event in events {
      seq += 1
      event["seq"] = .number(Double(seq))
      #expect(applied(.object(event), &state))
    }
    return state
  }

  @Test func answerGrowsWithItsTool() {
    let call: JSON = [
      "kind": "tool", "ts": 1300, "id": "t1", "name": "run_terminal_command", "title": "git status",
      "status": "in_progress", "input": "{}",
    ]
    var ended = call.object ?? [:]
    ended["status"] = "completed"
    ended["endTs"] = 1500
    ended["exitCode"] = 0
    let state = state([
      ["type": "turn", "turn": ["turnId": "u1", "phase": "running", "startedAt": 1100]],
      ["type": "ops", "ops": [["op": "push", "entry": ["kind": "assistant", "ts": 1200, "text": "I "]]]],
      [
        "type": "ops",
        "ops": [
          ["op": "text", "index": 1, "append": "look", "endTs": 1250], ["op": "push", "entry": call],
          ["op": "text", "index": 2, "append": "lost"], ["op": "text", "index": 9, "append": "lost"],
        ],
      ],
      [
        "type": "ops",
        "ops": [
          ["op": "set", "index": 2, "entry": .object(ended)], ["op": "context", "used": 4096],
          ["op": "metric", "metric": ["ts": 1600, "inputTokens": 10, "outputTokens": 20, "decodeTps": 41.5]],
        ],
      ],
    ])
    #expect(state.isBusy)
    #expect(state.entries.count == 3)
    #expect(state.entries[1].body == .assistant(text: "I look"))
    #expect(state.entries[1].endAt == Date(timeIntervalSince1970: 1.25))
    guard case .tool(let tool) = state.entries[2].body else { return #expect(Bool(false), "not a tool") }
    #expect(tool.status == "completed" && tool.exitCode == 0 && !tool.isRunning)
    #expect(state.contextUsed == 4096)
    #expect(state.metrics.first?.decodeTps == 41.5)
  }

  @Test func picturesOfACallHaveTheirSize() {
    let call: JSON = [
      "kind": "tool", "ts": 1300, "id": "t1", "name": "read_file", "title": "qr.png", "status": "completed",
      "pictures": [["n": 0, "bytes": 6539, "width": 201, "height": 200], ["n": 1, "bytes": 3, "page": 4]],
    ]
    let state = state([["type": "ops", "ops": [["op": "push", "entry": call]]]])
    guard case .tool(let tool)? = state.entries.last?.body else { return #expect(Bool(false), "not a tool") }
    #expect(tool.pictures.map(\.size) == [CGSize(width: 201, height: 200), nil])
    #expect(tool.pictures.map(\.page) == [nil, 4])
  }

  @Test func turnEnds() {
    let state = state([
      ["type": "turn", "turn": ["turnId": "u1", "phase": "running", "startedAt": 1100]],
      ["type": "retry", "retry": ["cause": "busy", "attempts": 2, "max": 5]],
      ["type": "retry", "retry": nil],
      ["type": "turn", "turn": nil, "turnId": "u1", "outcome": "completed"],
      ["type": "conversation", "conversation": Self.conversation("Test run")],
    ])
    #expect(!state.isBusy && state.retry == nil)
    #expect(state.lastEnd?.turnId == "u1" && state.lastEnd?.outcome == "completed")
    #expect(state.conversation?.title == "Test run")
  }

  @Test func cardsOpenAndClose() {
    func card(_ id: String, _ title: String) -> JSON {
      ["id": .string(id), "toolCallId": "t1", "openedAt": 1400, "kind": "permission", "title": .string(title)]
    }
    let open: [[String: JSON]] = [
      ["type": "interaction", "interaction": card("a", "one")],
      ["type": "interaction", "interaction": card("b", "two")],
      ["type": "interaction", "interaction": card("a", "one again")],
    ]
    #expect(state(open).interactions.map(\.id) == ["b", "a"])
    let closed = state(open + [["type": "interaction-closed", "id": "b", "reason": "answered"]])
    #expect(closed.interactions.map(\.id) == ["a"])
    guard case .permission(let ask) = closed.interactions.first?.body else { return #expect(Bool(false), "no card") }
    #expect(ask.title == "one again")
  }

  @Test func marksAndNotices() {
    let state = state([
      ["type": "notice", "notice": ["code": "low-disk", "tone": "danger"]],
      ["type": "notice", "notice": ["code": "old-agent", "tone": "info"]],
      ["type": "notice-cleared", "code": "low-disk"],
      [
        "type": "permission-mark",
        "mark": ["kind": "denied", "at": 1, "toolCallId": "t1", "by": "rule", "ruleId": "r1", "words": "rm"],
      ],
      [
        "type": "permission-mark",
        "mark": ["kind": "denied", "at": 2, "toolCallId": "t2", "by": "rule", "ruleId": "r2", "words": "dd"],
      ],
      ["type": "permission-mark", "mark": ["kind": "mode", "at": 3, "mode": "auto", "from": "ask", "by": "user"]],
      ["type": "rule-gone", "ruleId": "r1"],
    ])
    #expect(state.notices.map(\.code) == ["old-agent"])
    #expect(
      state.permissionMarks.map(\.body) == [
        .denied(toolCallId: "t1", byRule: true, ruleId: "r1", words: nil),
        .denied(toolCallId: "t2", byRule: true, ruleId: "r2", words: "dd"),
        .mode(.auto, from: .ask, by: "user"),
      ])
  }

  @Test func queueCompactionAndRuns() {
    let state = state([
      [
        "type": "queue",
        "queue": ["items": [["id": "q1", "text": "Then this", "queuedAt": 1]], "held": ["why": "stopped"]],
      ],
      ["type": "compaction", "compaction": ["startedAt": 1]],
      [
        "type": "runs", "runs": [["runId": "r", "name": "ship", "status": "running", "live": true]],
        "ops": [["op": "push", "entry": ["kind": "wake", "ts": 1, "cause": "workflow"]]],
      ],
      ["type": "a-later-host", "value": 1],
    ])
    #expect(state.queue.items.map(\.text) == ["Then this"] && state.queue.held == .stopped)
    #expect(state.isCompacting)
    #expect(state.runs.map(\.name) == ["ship"])
    #expect(state.entries.count == 2)
  }

  @Test func syncReplacesEverything() {
    var state = state([
      ["type": "ops", "ops": [["op": "push", "entry": ["kind": "assistant", "ts": 1, "text": "old"]]]],
      ["type": "turn", "turn": ["turnId": "u1", "phase": "running", "startedAt": 1]],
    ])
    #expect(
      applied(Self.sync(seq: 2, ["lastEnd": ["turnId": "u1", "outcome": "cancelled"], "contextUsed": 5]), &state))
    #expect(state.entries.count == 1 && !state.isBusy)
    #expect(state.lastEnd?.outcome == "cancelled" && state.contextUsed == 5)
    #expect(applied(["type": "gone", "seq": 3, "reason": "deleted"], &state))
    #expect(state.gone == .deleted)
  }

  @Test func gapsNeedANewStream() {
    let ops: JSON = ["type": "ops", "seq": 9, "ops": []]
    var fresh = ThreadState()
    #expect(!applied(ops, &fresh))
    var state = state([])
    let before = state
    #expect(!applied(ops, &state))
    #expect(!applied(["type": "ops", "seq": 7, "ops": []], &state))
    #expect(!applied(["type": "ops", "ops": []], &state))
    #expect(state == before)
    #expect(applied(["type": "gone", "reason": "unknown"], &fresh))
    #expect(fresh.gone == .unknown && !fresh.isLoaded)
    #expect(applied(["type": "gone", "seq": 1, "reason": "unknown"], &state))
    #expect(state.gone == .unknown)
  }
}
