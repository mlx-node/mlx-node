import Foundation

/// An answer with views that the engine recorded, as the events of a conversation stream that asked for views. The
/// first event is a `sync` with the prompts, the last one a `sync` with the end state.
/// `packages/dashboard/scripts/dev/ui-fixtures.ts` writes them from `crates/mlx-genui/fixtures`.
struct UiFixture: Sendable {
  enum Name: String, Sendable, CaseIterable {
    case tokyo, genui, broken, budget, widgets, edits, parts, travel
  }

  let events: [JSON]

  init(_ name: Name) {
    let url = Bundle.module.url(forResource: "ui-\(name.rawValue)", withExtension: "json", subdirectory: "Fixtures")
    events = url.flatMap { try? Data(contentsOf: $0) }.flatMap { try? JSON(data: $0) }?.array ?? []
  }

  var prompts: [JSON] { events.first?.entries.array ?? [] }
  var end: JSON { events.last ?? .null }
  /// The events between the two `sync`s.
  var steps: ArraySlice<JSON> { events.dropFirst().dropLast() }

  /// A `ui` op or snapshot entry of the recording, for a conversation where its entry `e` is `places[e]`.
  static func moved(_ json: JSON, _ places: [Int: Int]) -> JSON {
    guard var fields = json.object else { return json }
    if let e = fields["e"]?.int, let place = places[e] { fields["e"] = .number(Double(place)) }
    if fields["op"]?.string == "cut", let from = fields["from"]?.int, let place = places[from] {
      fields["from"] = .number(Double(place))
    }
    return .object(fields)
  }
}

extension DemoData {
  /// Recordings one after another, settled, with a turn end after each answer.
  static func settled(_ names: [UiFixture.Name]) -> (entries: [JSON], ui: UiTrees) {
    var entries: [JSON] = []
    var snapshot: [JSON] = []
    let fixtures = names.map(UiFixture.init)
    let rows = fixtures.map { $0.end.entries.array.count * 2 }.reduce(0, +)
    for fixture in fixtures {
      var places: [Int: Int] = [:]
      for (index, entry) in fixture.end.entries.array.enumerated() {
        let ago = Double(rows - entries.count) * 40
        places[index] = entries.count
        var fields = entry.object ?? [:]
        fields["ts"] = time(ago)
        if entry.kind.string == "assistant" {
          fields["endTs"] = time(ago - 20)
          entries.append(.object(fields))
          entries.append(self.entry("turn-end", ago - 20, ["stopReason": "end_turn"]))
        } else {
          entries.append(.object(fields))
        }
      }
      snapshot += fixture.end.ui.array.map { UiFixture.moved($0, places) }
    }
    return (entries, UiTrees(.array(snapshot)))
  }
}

extension DemoChannel {
  /// Plays a recording as the answer to the last prompt, which stands for the recording's last prompt before it.
  /// A later prompt of the recording ends the turn and starts the next one.
  func replay(_ id: String, _ fixture: UiFixture, every seconds: Double) async {
    guard let start = threads[id]?.entries.count, start > 0 else { return }
    var places = [fixture.prompts.count - 1: start - 1]
    var next = fixture.prompts.count
    for event in fixture.steps {
      await wait(seconds)
      guard !Task.isCancelled, threads[id] != nil else { return }
      var ops: [JSON] = []
      for op in event.ops.array {
        switch op.op.string {
        case "push":
          let entry = JSON.object((op.entry.object ?? [:]).merging(["ts": DemoData.time(0)]) { $1 })
          if entry.kind.string == "user" {
            endTurn(id)
            places[next] = threads[id]?.entries.count
            push(id, "user", entry.object ?? [:])
            startTurn(id)
          } else {
            places[next] = threads[id]?.entries.count
            threads[id]?.entries.append(entry)
            ops.append(["op": "push", "entry": entry])
          }
          next += 1
        case "text":
          guard let index = op.index.int.flatMap({ places[$0] }), var entry = threads[id]?.entries[index].object else {
            continue
          }
          let end = DemoData.time(0)
          entry["text"] = .string((entry["text"]?.string ?? "") + (op.append.string ?? ""))
          entry["endTs"] = end
          threads[id]?.entries[index] = .object(entry)
          ops.append(["op": "text", "index": .number(Double(index)), "append": op.append, "endTs": end])
        default: break
        }
      }
      let ui = event.ui.array.map { UiFixture.moved($0, places) }
      guard !ops.isEmpty || !ui.isEmpty else { continue }
      threads[id]?.ui.apply(ui.map(UiOp.init))
      send(id, ui.isEmpty ? ["type": "ops", "ops": .array(ops)] : ["type": "ops", "ops": .array(ops), "ui": .array(ui)])
    }
  }

  /// Sends a `ui` change of one fence, as the host does after an input or a press.
  func sendUi(_ id: String, _ ops: [JSON]) {
    threads[id]?.ui.apply(ops.map(UiOp.init))
    send(id, ["type": "ops", "ops": [], "ui": .array(ops)])
  }

  /// The demo has no engine: a value the person sets stays as it is, and nothing that reads it changes.
  func takeInput(_ id: String, _ body: JSON) throws(RemoteError) {
    guard let place = fence(id, body), let name = body.name.string, let live = place.fence.live,
      let client = body.client.string, let n = body.n.int
    else { throw DemoChannel.refuse("The answer changed. Try again.", status: 409) }
    var values = live.values
    values[name] = body.value
    let echo = live.echo.merging([client: n]) { max($0, $1) }
    let next = UiLive(values: values, sent: live.sent, echo: echo)
    sendUi(id, [["op": "live", "e": .number(Double(place.entry)), "f": .number(Double(place.fence.f)), "live": next.json]])
  }

  /// A press that sent: its mark comes before the answer.
  func markSent(_ id: String, _ event: JSON) {
    guard event.kind.string == "send", let node = event.node.string, let place = fence(id, event) else { return }
    let live = place.fence.live ?? UiLive()
    guard !live.sent.contains(node) else { return }
    let next = UiLive(values: live.values, sent: live.sent + [node], echo: live.echo)
    sendUi(id, [["op": "live", "e": .number(Double(place.entry)), "f": .number(Double(place.fence.f)), "live": next.json]])
  }

  private func fence(_ id: String, _ ref: JSON) -> (entry: Int, fence: UiFenceState)? {
    guard let entry = ref.entry.int, let ordinal = ref.ordinal.int,
      let fence = threads[id]?.ui.entries[entry]?.fences.first(where: { $0.f == ordinal }),
      fence.meta.key == ref.key.string, fence.meta.status == .settled
    else { return nil }
    return (entry, fence)
  }
}
