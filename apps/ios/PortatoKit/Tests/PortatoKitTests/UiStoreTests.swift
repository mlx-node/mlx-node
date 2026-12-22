import Foundation
import Testing

@testable import PortatoKit

@MainActor private final class Posted {
  var inputs: [UiInput] = []
}

@MainActor @Suite struct UiStoreTests {
  private static func fence(_ e: Int, _ f: Int, roots: [String], status: String = "streaming", key: JSON = nil)
    -> JSON
  {
    [
      "op": "fence", "e": .number(Double(e)), "f": .number(Double(f)),
      "meta": [
        "kind": "inline", "status": .string(status), "head": "<Card", "roots": .array(roots.map(JSON.string)),
        "errors": [], "key": key,
      ],
    ]
  }

  private static func node(_ e: Int, _ f: Int, _ id: String, _ tag: String, kids: [String]? = nil, text: String? = nil)
    -> JSON
  {
    var node: [String: JSON] = ["id": .string(id), "tag": .string(tag), "props": [:]]
    if let kids { node["kids"] = .array(kids.map(JSON.string)) }
    if let text { node["text"] = .string(text) }
    return ["op": "node", "e": .number(Double(e)), "f": .number(Double(f)), "node": .object(node)]
  }

  @Test func decodesEveryFixture() throws {
    for name in UiFixture.Name.allCases {
      let fixture = UiFixture(name)
      #expect(fixture.events.first?.type == "sync" && fixture.end.type == "sync", "\(name)")
      let trees = UiTrees(fixture.end.ui)
      #expect(!trees.entries.isEmpty, "\(name)")
      #expect(trees.entries.count == fixture.end.ui.array.count, "\(name): every entry of the snapshot")
      for (e, entry) in trees.entries {
        let sent = fixture.end.ui.array.first { $0.e.int == e }?.fences.array.count
        #expect(entry.fences.count == sent, "\(name): every fence of entry \(e)")
        for fence in entry.fences {
          #expect(fence.isWhole, "\(name): fence \(fence.f) of entry \(e)")
          #expect(fence.meta.key != nil, "\(name): settled fences have keys")
        }
      }
    }
  }

  @Test func eventsReplayToTheSnapshot() throws {
    for name in UiFixture.Name.allCases {
      let fixture = UiFixture(name)
      let store = UiStore()
      store.reset(try #require(fixture.events.first).ui)
      #expect(store.entries.isEmpty)
      for event in fixture.steps { store.apply(event.ui.array) }
      #expect(store.entries == UiTrees(fixture.end.ui).entries, "\(name)")
      for (e, entry) in store.entries { #expect(store.fences(e) == entry.fences, "\(name): entry \(e)") }
    }
  }

  @Test func theTokyoAnswerDrawsItsParts() throws {
    let fixture = UiFixture(.tokyo)
    let store = UiStore()
    store.reset(fixture.end.ui)
    let fence = try #require(store.fences(1).first)
    #expect(fence.meta.kind == .inline && fence.meta.status == .settled)
    let card = try #require(fence.meta.roots.compactMap { fence.nodes[$0] }.first { $0.tag == "Card" })
    #expect(card.props["title"] == "Tokyo, 3 days")
    #expect(card.kids.compactMap { fence.nodes[$0]?.tag } == ["Columns", "Table", "Slider", "Text", "Button"])
    #expect(fence.live?.values["nights"] == 5 && fence.live?.sent == ["1/4"])
  }

  @Test func skipsAnUnknownOp() {
    let store = UiStore()
    let ops = [Self.fence(1, 0, roots: ["0"]), Self.node(1, 0, "0", "Text", text: "Hi")]
    store.apply([["op": "sparkle", "e": 1, "f": 0], ops[0], ["op": "zoom"], ops[1]])
    let plain = UiStore()
    plain.apply(ops)
    #expect(store.entries == plain.entries && store.fences(1).first?.nodes["0"]?.text == "Hi")
  }

  @Test func idsResolveAfterTheWholeEvent() {
    let store = UiStore()
    store.apply([Self.fence(1, 0, roots: ["0"]), Self.node(1, 0, "0", "Card", kids: ["0/0"]), Self.node(1, 0, "0/0", "Text", text: "A")])
    #expect(store.fences(1).first?.nodes.count == 2)
    store.apply([
      ["op": "text", "e": 1, "f": 0, "id": "0/0", "append": "B"],
      ["op": "kids", "e": 1, "f": 0, "id": "0", "append": ["0/1"]],
      Self.node(1, 0, "0/1", "Badge", text: "New"),
    ])
    let fence = store.fences(1).first
    #expect(fence?.nodes["0/0"]?.text == "AB" && fence?.nodes["0"]?.kids == ["0/0", "0/1"])
  }

  @Test func aFenceThatCannotApplyWaitsForTheNextSync() {
    let store = UiStore()
    store.apply([
      Self.fence(1, 0, roots: ["0"]), Self.node(1, 0, "0", "Text", text: "A"),
      Self.fence(1, 1, roots: ["0"]), Self.node(1, 1, "0", "Text", text: "B"),
    ])
    store.apply([["op": "text", "e": 1, "f": 0, "id": "missing", "append": "x"]])
    #expect(store.fences(1).map(\.f) == [1])
    // Later ops of that fence wait too: the text below it still draws.
    store.apply([Self.node(1, 0, "0", "Text", text: "C"), Self.fence(1, 0, roots: ["0"])])
    #expect(store.fences(1).map(\.f) == [1])
    // A fence whose roots never came is dropped once the event is in.
    store.apply([Self.fence(2, 0, roots: ["9"])])
    #expect(store.fences(2).isEmpty)
    // The next sync brings them back.
    store.reset([
      ["e": 1, "fences": [["f": 0, "meta": Self.fence(1, 0, roots: ["0"]).meta, "nodes": [Self.node(1, 0, "0", "Text", text: "A").node]]]]
    ])
    #expect(store.fences(1).map(\.f) == [0])
    store.apply([["op": "text", "e": 1, "f": 0, "id": "0", "append": "!"]])
    #expect(store.fences(1).first?.nodes["0"]?.text == "A!")
  }

  @Test func dropAndCutRemoveFencesAndEntries() {
    let store = UiStore()
    for e in [1, 3] {
      store.apply([
        Self.fence(e, 0, roots: ["0"]), Self.node(e, 0, "0", "Text", text: "A"),
        Self.fence(e, 1, roots: ["0"]), Self.node(e, 1, "0", "Text", text: "B"),
      ])
    }
    store.apply([["op": "drop", "e": 1, "from": 1]])
    #expect(store.fences(1).map(\.f) == [0] && store.fences(3).count == 2)
    store.apply([["op": "cut", "from": 2]])
    #expect(store.fences(3).isEmpty && store.entries.keys.sorted() == [1])
    store.apply([["op": "drop", "e": 1, "from": 0]])
    #expect(store.entries.isEmpty)
  }

  @Test func resetTakesTheSnapshot() {
    let store = UiStore()
    store.reset(UiFixture(.genui).end.ui)
    #expect(store.fences(1).map(\.meta.kind) == [.inline, .inline, .pass])
    store.reset(UiFixture(.widgets).end.ui)
    #expect(store.entries.keys.sorted() == [1, 3, 5] && store.fences(1).count == 1)
    store.reset(nil)
    #expect(store.entries.isEmpty && store.fences(1).isEmpty)
  }

  @Test func anInputShowsAtOnceUntilTheHostHasIt() async throws {
    let clock = ManualClock()
    let store = UiStore(clock: clock)
    store.reset(UiFixture(.tokyo).end.ui)
    let posted = Posted()
    store.post = { input in posted.inputs.append(input) }
    let key = try #require(store.fences(1).first?.meta.key)
    let fence = UiFenceRef(entry: 1, ordinal: 0, key: key)
    store.input(fence, name: "nights", value: 6)
    #expect(store.fences(1).first?.live?.values["nights"] == 6)
    #expect(store.entries[1]?.fences.first?.live?.values["nights"] == 5)
    try await eventually("the first input") { await MainActor.run { posted.inputs.count == 1 } }
    // Values of the same frame go as one.
    store.input(fence, name: "nights", value: 7)
    store.input(fence, name: "nights", value: 2)
    try await clock.pass(UiStore.frame)
    try await eventually("the last value") { await MainActor.run { posted.inputs.count == 2 } }
    #expect(posted.inputs.map(\.value) == [6, 2] && posted.inputs.map(\.n) == [1, 2])
    #expect(posted.inputs.first?.client == store.client)
    // The host applied the first one only: the phone keeps its own value.
    let live: JSON = ["values": ["nights": 6], "sent": ["1/4"], "echo": [store.client: 1]]
    store.apply([["op": "live", "e": 1, "f": 0, "live": live]])
    #expect(store.fences(1).first?.live?.values["nights"] == 2)
    var applied = live.object ?? [:]
    applied["values"] = ["nights": 2]
    applied["echo"] = [store.client: 2]
    store.apply([["op": "live", "e": 1, "f": 0, "live": .object(applied)]])
    #expect(store.fences(1).first?.live?.values["nights"] == 2)
    // The host's next value wins once the echo is gone.
    applied["values"] = ["nights": 3]
    store.apply([["op": "live", "e": 1, "f": 0, "live": .object(applied)]])
    #expect(store.fences(1).first?.live?.values["nights"] == 3)
  }

  @Test func whatIsKeptHasTheValuesOfItsWords() throws {
    let store = UiStore(clock: ManualClock())
    store.reset(UiFixture(.tokyo).end.ui)
    let fence = UiFenceRef(entry: 1, ordinal: 0, key: try #require(store.fences(1).first?.meta.key))
    #expect(store.fences(1).first?.meta.reads.contains("nights") == true)
    store.input(fence, name: "nights", value: 1)
    store.input(fence, name: "note", value: "a")
    #expect(store.fences(1).first?.live?.values["nights"] == 1)
    #expect(store.agreed(fence)?.live?.values["nights"] == 5 && store.agreed(fence)?.live?.values["note"] == "a")
    #expect(store.agreed(UiFenceRef(entry: 1, ordinal: 0, key: "gone")) == nil)
  }

  @Test func anEchoTheHostNeverConfirmsGoes() async throws {
    let clock = ManualClock()
    let store = UiStore(clock: clock)
    store.reset(UiFixture(.tokyo).end.ui)
    store.post = { _ in }
    let key = try #require(store.fences(1).first?.meta.key)
    store.input(UiFenceRef(entry: 1, ordinal: 0, key: key), name: "nights", value: 1)
    try await clock.pass(UiStore.echoLife)
    try await eventually("the echo goes") { await MainActor.run { store.fences(1).first?.live?.values["nights"] == 5 } }
  }

  @Test func aRefusedInputGoesBackAndSaysWhy() async throws {
    let store = UiStore(clock: ManualClock())
    store.reset(UiFixture(.tokyo).end.ui)
    store.post = { _ throws(RemoteError) in throw .refused(message: "The answer changed.", code: "ui-stale", reason: nil, status: 409) }
    let key = try #require(store.fences(1).first?.meta.key)
    store.input(UiFenceRef(entry: 1, ordinal: 0, key: key), name: "nights", value: 1)
    try await eventually("the refusal") { await MainActor.run { store.problem(1, key: key) == "The answer changed." } }
    #expect(store.fences(1).first?.live?.values["nights"] == 5)
  }

  @Test func aNewSentMarkIsFreshForAMoment() async throws {
    let clock = ManualClock()
    let store = UiStore(clock: clock)
    store.reset(UiFixture(.widgets).end.ui)
    let fence = try #require(store.fences(5).first)
    let key = try #require(fence.meta.key)
    let choice = try #require(fence.nodes.values.first { $0.tag == "Choice" })
    let option = try #require(choice.kids.first)
    #expect(!store.isFresh(5, key: key, node: option))
    store.apply([["op": "live", "e": 5, "f": 0, "live": ["values": [:], "sent": [.string(option)]]]])
    #expect(store.isFresh(5, key: key, node: option))
    try await clock.pass(UiStore.checkLife)
    try await eventually("the mark settles") { await MainActor.run { !store.isFresh(5, key: key, node: option) } }
    #expect(store.fences(5).first?.live?.sent == [option])
    // A reload shows the same mark without the moment.
    store.reset(UiFixture(.genui).end.ui)
    #expect(!store.isFresh(1, key: store.fences(1)[1].meta.key ?? "", node: "0/0"))
  }

  /// A held press goes only to a part that the person can still press.
  @Test func aPressNeedsALivePart() throws {
    func fence(_ status: String, _ nodes: [UiNode]) throws -> UiFenceState {
      let meta = try #require(
        UiFenceMeta(["kind": "inline", "status": .string(status), "head": "<Card", "roots": ["c", "b"], "errors": []]))
      return UiFenceState(f: 0, meta: meta, nodes: Dictionary(uniqueKeysWithValues: nodes.map { ($0.id, $0) }))
    }
    let card = UiNode(id: "c", tag: "Card", kids: ["o"])
    let option = UiNode(id: "o", tag: "Option", props: ["send": "Pick"])
    let button = UiNode(id: "b", tag: "Button", props: ["send": "Book"])
    let ref = UiFenceRef(entry: 1, ordinal: 0, key: "k")
    let press = UiEvent(ref, node: "o", kind: .send), fix = UiEvent(ref, node: "", kind: .fix)
    #expect(try fence("settled", [card, option, button]).allows(press))
    #expect(try fence("settled", [card, option, button]).allows(UiEvent(ref, node: "b", kind: .send)))
    #expect(try !fence("streaming", [card, option, button]).allows(press))
    #expect(try !fence("settled", [UiNode(id: "c", tag: "Card", hidden: true), option]).allows(press), "a hidden part")
    #expect(try !fence("settled", [UiNode(id: "c", tag: "Card"), option]).allows(press), "no longer a kid")
    #expect(try !fence("settled", [card, UiNode(id: "o", tag: "Option", props: ["send": "Pick"], hidden: true)])
      .allows(press))
    #expect(try !fence("settled", [card, UiNode(id: "o", tag: "Option", props: ["send": "Pick", "disabled": true])])
      .allows(press))
    #expect(try !fence("settled", [card, UiNode(id: "o", tag: "Option", props: ["send": ""])]).allows(press))
    #expect(try !fence("settled", [card]).allows(press), "gone")
    #expect(try fence("broken", []).allows(fix) && fence("failed", []).allows(fix))
    #expect(try !fence("settled", [card, option]).allows(fix))
  }
}
