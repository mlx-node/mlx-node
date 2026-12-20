import Foundation
import Testing

@testable import PortatoKit

@Suite struct BackgroundTests {
  private func state(hot: Bool = true, _ entries: [JSON], _ more: [String: JSON] = [:]) -> ThreadState {
    var event: [String: JSON] = [
      "type": "sync", "seq": 1,
      "conversation": ["id": "c1", "mode": "work", "modelId": "qwen", "hot": .bool(hot), "permissionMode": "ask"],
      "entries": .array(entries), "runs": [], "live": [:],
    ]
    event.merge(more) { $1 }
    var state = ThreadState()
    let isApplied = state.apply(.object(event))
    #expect(isApplied)
    return state
  }
  private func agent(_ id: String, at ts: Int, run: String? = nil, _ more: [String: JSON] = [:]) -> JSON {
    var entry: [String: JSON] = [
      "kind": "subagent", "ts": .number(Double(ts)), "childId": .string(id), "type": "explore",
      "description": .string("Agent \(id)"),
    ]
    if let run { entry["run"] = .string(run) }
    return .object(entry.merging(more) { $1 })
  }
  private func live(_ id: String, run: JSON = nil, stopping: Bool = false, messages: String = "on") -> JSON {
    ["childId": .string(id), "run": run, "attempts": [.string(id)], "stopping": .bool(stopping), "messages": .string(messages)]
  }

  @Test func runningWorkIsInStartOrder() {
    let state = state(
      [
        agent("a", at: 300),
        ["kind": "tool", "ts": 100, "id": "t", "name": "bash", "title": "npm run dev", "status": "completed",
          "task": ["id": "k1", "kind": "command", "label": ""]],
        ["kind": "tool", "ts": 110, "id": "u", "name": "bash", "title": "old", "status": "completed",
          "task": ["id": "k2", "kind": "command", "label": "", "endTs": 120]],
        ["kind": "workflow", "ts": 200, "updatedTs": 210, "runId": "r1", "name": "review", "status": "running",
          "elapsedMs": 5, "phases": [], "agentsUsed": 1, "agentBudget": 8, "agents": []],
        agent("b", at: 250, run: "r1"), agent("c", at: 260, ["status": "completed", "endTs": 270]),
      ],
      [
        "runs": [["runId": "r1", "name": "review", "status": "running", "live": true, "stopping": false]],
        "live": ["agents": [live("a"), live("b", run: "r1")], "tasks": [["id": "k1", "kind": "command", "stopping": false]]],
      ])
    #expect(state.running.map(\.id) == ["task:k1", "run:r1", "agent:a"])
    guard case .task(let task) = state.running[0], case .run(let run) = state.running[1],
      case .agent(let agent) = state.running[2]
    else { return #expect(Bool(false), "wrong kinds") }
    #expect(task.title == "npm run dev" && task.canStop)
    #expect(run.canStop && run.agents.map(\.id) == ["b"] && run.agents[0].canStop && !run.agents[0].canMessage)
    #expect(agent.canStop && agent.canMessage)
  }

  @Test func nothingRunsWithoutTheAgent() {
    let schedule: JSON = [
      "kind": "tool", "ts": 100, "id": "t", "name": "schedule", "title": "Schedule", "status": "completed",
      "schedule": ["id": "s1", "prompt": "Check CI", "repeat": "every 5 minutes", "nextTs": 900],
    ]
    let cold = state(hot: false, [agent("a", at: 300), schedule])
    #expect(cold.running.isEmpty)
    #expect(cold.agents(of: nil).map(\.state) == [.unfinished])
    #expect(cold.schedules.map(\.state) == [.paused])
    let removing = state([schedule], ["live": ["schedules": [["id": "s1", "deleting": "removing", "firing": nil]]]])
    #expect(removing.schedules.first?.canDelete == false)
    #expect(removing.schedules.first?.every == "every 5 minutes")
  }

  @Test func aRetryTakesTheRowOfItsAgent() {
    let state = state([
      ["kind": "workflow", "ts": 1, "updatedTs": 90, "runId": "r1", "name": "x", "status": "complete", "elapsedMs": 5,
        "phases": [], "agentsUsed": 2, "agentBudget": nil,
        "agents": [
          ["agentId": "b", "label": "verify", "phase": "Check", "state": "failed", "tokens": 900, "durationMs": 70],
          ["agentId": "z", "label": "only here", "phase": nil, "state": "done", "tokens": 5, "durationMs": 1],
        ]],
      agent("a", at: 10, run: "r1", ["status": "completed", "endTs": 20, "durationMs": 10, "tokensUsed": 100]),
      agent("b", at: 21, run: "r1", ["status": "completed", "endTs": 80, "durationMs": 59, "retryOf": "a"]),
    ])
    let rows = state.agents(of: "r1")
    #expect(rows.map(\.label) == ["verify", "only here"])
    #expect(rows[0].id == "b" && rows[0].attempts == ["a", "b"] && rows[0].state == .failed && rows[0].tokensUsed == 900)
    #expect(rows[1].state == .done && state.agents(of: nil).isEmpty)
  }

  @Test func goalButtonsFollowItsStatus() {
    func goal(_ status: String) -> JSON {
      ["kind": "goal", "ts": 10, "goalId": "g", "objective": "Ship", "status": .string(status), "phase": "",
        "tokensUsed": 5, "elapsedMs": 1000, "asOf": 50]
    }
    #expect(state([goal("active")]).goal?.actions == [.pause])
    #expect(state(hot: false, [goal("active")]).goal?.state == .cold)
    #expect(state([goal("user_paused")]).goal?.actions == [.resume, .clear])
    #expect(state([goal("budget_limited")]).goal?.actions == [.clear])
    #expect(state([goal("cleared")]).goal == nil)
    #expect(state([goal("complete")]).goal?.state == .done)
    #expect(state([goal("complete"), ["kind": "user", "ts": 60, "text": "Next"]]).goal == nil)
    #expect(state([goal("active")]).openGoalEntry == 0 && state([goal("complete")]).openGoalEntry == nil)
    #expect(state([goal("active")]).goal?.elapsedMs(at: Date(timeIntervalSince1970: 1.05)) == 2000)
  }

  @Test(arguments: [
    ("git status", "git"), ("/usr/bin/git log | head", "git"), ("cd app && npm test", "npm"), ("cd a; cd b; vp test", "vp"),
    ("FOO=1 sudo -E cargo build", "cargo"), ("'my tool' x", "my tool"), ("echo hi 2>&1 | git x", "echo"),
    ("head x | git", "head"), ("C:\\\\bin\\\\GH.exe pr", "GH.exe"), ("cd only", "cd"), ("\"a b\"/git", "git"),
  ])
  func programOfACommand(line: String, name: String) { #expect(CommandProgram.name(line) == name) }

  @Test func marksOfPrograms() {
    #expect(CommandProgram.name("   ") == nil)
    #expect(CommandProgram.brand("GH.exe") == "github")
    #expect(CommandProgram.brand("python3.12") == "python" && CommandProgram.brand("pythonista") == nil)
    #expect(CommandProgram.brand("ls") == nil)
    #expect(CommandProgram.brand("pwsh.exe") == "powershell" && CommandProgram.brand("powershell") == "powershell")
    #expect(CommandProgram.brand("WSL.EXE") == "wsl" && CommandProgram.brand("wslg") == "wsl")
  }

  @Test func monitorToolRowUsesRadar() {
    #expect(ToolCall.monitorSymbol == "radar")
    #expect(ToolCall.fallbackSymbol(name: "monitor", isMonitorTask: false) == "radar")
    #expect(ToolCall.fallbackSymbol(name: "run_terminal_command", isMonitorTask: true) == "radar")
    #expect(ToolCall.fallbackSymbol(name: "search_tool", isMonitorTask: false) == "wrench.adjustable")
    let call = ToolCall([
      "id": "m1", "name": "monitor", "title": "[monitor] WeChat new messages (freq: 5s)", "status": "completed",
      "task": ["id": "b2", "kind": "monitor", "label": "WeChat new messages"],
    ])
    #expect(call.task?.isMonitor == true)
    #expect(ToolCall.fallbackSymbol(name: call.name, isMonitorTask: call.task?.isMonitor == true) == "radar")
  }

  @Test func slashText() {
    func read(_ text: String, _ mode: ChatMode = .work) -> Slash.Reading { Slash.read(text, mode: mode, names: ["goal", "Fix"]) }
    #expect(read("hello /goal") == .text)
    #expect(read("  /undo") == .app(.rewind, rest: ""))
    #expect(read("/plan build it") == .app(.plan, rest: "build it") && read("/plan", .chat) == .refused("plan"))
    #expect(read("/Goal ship") == .agent("goal") && read("/fix x") == .agent("fix"))
    #expect(read("/goal x", .chat) == .refused("goal"))
    #expect(read("/yolo") == .refused("yolo") && read("/") == .refused("") && read("/usr/bin") == .refused("usr/bin"))
    #expect(read("/user:commit fix") == .agent("user:commit"))
    #expect(read("/other") == .refused("other") && Slash.read("/other", mode: .work, names: nil) == .agent("other"))
    #expect(Slash.typed("/co") == "co" && Slash.typed("/co x") == nil && Slash.typed("co") == nil)
  }
}
