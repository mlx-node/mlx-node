import Foundation

/// One part of a view that the host built from a `ui` fence of an answer.
public struct UiNode: Sendable, Equatable, Identifiable {
  public let id: String
  /// A catalog tag, `Group` (only its kids draw) or `Broken` (`props.reason`).
  public let tag: String
  public let props: [String: JSON]
  public let kids: [String]
  public let text: String?
  /// Its `when` is false: neither it nor its kids draw.
  public let hidden: Bool

  public init(
    id: String, tag: String, props: [String: JSON] = [:], kids: [String] = [], text: String? = nil,
    hidden: Bool = false
  ) {
    (self.id, self.tag, self.props, self.kids, self.text, self.hidden) = (id, tag, props, kids, text, hidden)
  }

  public init?(_ json: JSON) {
    guard let id = json.id.string, let tag = json.tag.string else { return nil }
    self.init(
      id: id, tag: tag, props: json.props.object ?? [:], kids: json.kids.array.compactMap(\.string),
      text: json.text.string, hidden: json.hidden.bool == true)
  }

  func adding(text more: String) -> UiNode {
    UiNode(id: id, tag: tag, props: props, kids: kids, text: (text ?? "") + more, hidden: hidden)
  }

  func adding(kids more: [String]) -> UiNode {
    UiNode(id: id, tag: tag, props: props, kids: kids + more, text: text, hidden: hidden)
  }

  var json: JSON {
    var fields: [String: JSON] = ["id": .string(id), "tag": .string(tag), "props": .object(props)]
    if !kids.isEmpty { fields["kids"] = .array(kids.map(JSON.string)) }
    if let text { fields["text"] = .string(text) }
    if hidden { fields["hidden"] = true }
    return .object(fields)
  }
}

public struct UiError: Sendable, Equatable {
  public let line: Int
  public let col: Int
  public let code: String
  public let message: String

  init?(_ json: JSON) {
    guard let line = json.line.int, let col = json.col.int else { return nil }
    (self.line, self.col) = (line, col)
    code = json.code.string ?? ""
    message = json.message.string ?? ""
  }

  var json: JSON {
    ["line": .number(Double(line)), "col": .number(Double(col)), "code": .string(code), "message": .string(message)]
  }
}

public struct UiFenceMeta: Sendable, Equatable {
  public enum Kind: String, Sendable { case inline, pass }
  public enum Status: String, Sendable { case streaming, settled, broken, waiting, failed }
  public let kind: Kind
  public let status: Status
  /// The first 32 UTF-16 units of the fence body: it finds the code block of the fence.
  public let head: String
  public let roots: [String]
  public let errors: [UiError]
  /// Present once settled. Every action on the fence names it.
  public let key: String?
  /// A pass fence with an error: the text of the pass.
  public let source: String?
  /// Once settled: the state names that an expression reads. A control of any other name changes nothing else.
  public let reads: Set<String>

  init?(_ json: JSON) {
    guard let kind = json.kind.string.flatMap(Kind.init), let status = json.status.string.flatMap(Status.init)
    else { return nil }
    (self.kind, self.status) = (kind, status)
    head = json.head.string ?? ""
    roots = json.roots.array.compactMap(\.string)
    errors = json.errors.array.compactMap(UiError.init)
    key = json.key.string
    source = json.source.string
    reads = Set(json.reads.array.compactMap(\.string))
  }

  var json: JSON {
    var fields: [String: JSON] = [
      "kind": .string(kind.rawValue), "status": .string(status.rawValue), "head": .string(head),
      "roots": .array(roots.map(JSON.string)), "errors": .array(errors.map(\.json)),
    ]
    if let key { fields["key"] = .string(key) }
    if let source { fields["source"] = .string(source) }
    if !reads.isEmpty { fields["reads"] = .array(reads.sorted().map(JSON.string)) }
    return .object(fields)
  }
}

/// The values of a fence's state, and which of its buttons and options sent.
public struct UiLive: Sendable, Equatable {
  public let values: [String: JSON]
  public let sent: [String]
  /// Per client id, the number of the last input that the host applied.
  public let echo: [String: Int]

  public init(values: [String: JSON] = [:], sent: [String] = [], echo: [String: Int] = [:]) {
    (self.values, self.sent, self.echo) = (values, sent, echo)
  }

  init(_ json: JSON) {
    values = json.values.object ?? [:]
    sent = json.sent.array.compactMap(\.string)
    echo = (json.echo.object ?? [:]).compactMapValues(\.int)
  }

  var json: JSON {
    var fields: [String: JSON] = ["values": .object(values), "sent": .array(sent.map(JSON.string))]
    if !echo.isEmpty { fields["echo"] = .object(echo.mapValues { .number(Double($0)) }) }
    return .object(fields)
  }
}

public struct UiFenceState: Sendable, Equatable {
  /// The place of the fence among the UI fences of its entry.
  public let f: Int
  public var meta: UiFenceMeta
  public var nodes: [String: UiNode]
  public var live: UiLive?

  public init(f: Int, meta: UiFenceMeta, nodes: [String: UiNode] = [:], live: UiLive? = nil) {
    (self.f, self.meta, self.nodes, self.live) = (f, meta, nodes, live)
  }

  /// Nil when a part of the tree is missing.
  init?(_ json: JSON) {
    guard let f = json.f.int, let meta = UiFenceMeta(json.meta) else { return nil }
    let nodes = json.nodes.array.compactMap(UiNode.init)
    self.init(
      f: f, meta: meta, nodes: Dictionary(nodes.map { ($0.id, $0) }) { $1 },
      live: json.live.isNull ? nil : UiLive(json.live))
    guard isWhole else { return nil }
  }

  /// Whether the parts drawn from the roots hold this node: none on its way is hidden, and it is at most 64 deep.
  func shows(_ id: String) -> Bool {
    var seen: Set<String> = []
    func holds(_ at: String, _ depth: Int) -> Bool {
      guard depth < 64, let node = nodes[at], !node.hidden, seen.insert(at).inserted else { return false }
      return at == id || node.kids.contains { holds($0, depth + 1) }
    }
    return meta.roots.contains { holds($0, 0) }
  }

  /// Whether a press can go with this tree: Fix while the view did not draw; a `Button` or an `Option` that is drawn
  /// and live, with a message.
  func allows(_ event: UiEvent) -> Bool {
    switch event.kind {
    case .fix:
      return meta.kind == .inline && (meta.status == .broken || meta.status == .failed)
    case .send:
      guard meta.status == .settled, shows(event.node), let node = nodes[event.node] else { return false }
      return node.props["disabled"]?.bool != true && node.props["send"]?.string?.isEmpty == false
    }
  }

  /// Every root and every kid has its node.
  var isWhole: Bool {
    meta.roots.allSatisfy { nodes[$0] != nil } && nodes.values.allSatisfy { $0.kids.allSatisfy { nodes[$0] != nil } }
  }

  var json: JSON {
    var fields: [String: JSON] = [
      "f": .number(Double(f)), "meta": meta.json,
      "nodes": .array(nodes.keys.sorted().compactMap { nodes[$0]?.json }),
    ]
    if let live { fields["live"] = live.json }
    return .object(fields)
  }
}

public struct UiEntryState: Sendable, Equatable {
  /// By ``UiFenceState/f``.
  public var fences: [UiFenceState]

  public init(fences: [UiFenceState] = []) { self.fences = fences }
}

/// Where a fence is, and which answer text it was built from.
public struct UiFenceRef: Sendable, Hashable {
  public let entry: Int
  public let ordinal: Int
  public let key: String

  public init(entry: Int, ordinal: Int, key: String) { (self.entry, self.ordinal, self.key) = (entry, ordinal, key) }

  var json: JSON { ["entry": .number(Double(entry)), "ordinal": .number(Double(ordinal)), "key": .string(key)] }
}

/// A press that starts a turn: a `Button` or an `Option` sent, or the person asked to fix a broken view.
public struct UiEvent: Sendable, Equatable {
  public enum Kind: String, Sendable { case send, fix }
  public let entry: Int
  public let ordinal: Int
  public let key: String
  /// The node of the `Button` or `Option`; empty for Fix.
  public let node: String
  public let kind: Kind

  public init(entry: Int, ordinal: Int, key: String, node: String, kind: Kind) {
    (self.entry, self.ordinal, self.key, self.node, self.kind) = (entry, ordinal, key, node, kind)
  }

  public init(_ fence: UiFenceRef, node: String, kind: Kind) {
    self.init(entry: fence.entry, ordinal: fence.ordinal, key: fence.key, node: node, kind: kind)
  }

  var json: JSON {
    [
      "entry": .number(Double(entry)), "ordinal": .number(Double(ordinal)), "key": .string(key), "node": .string(node),
      "kind": .string(kind.rawValue),
    ]
  }
}

/// A new value of a bound control.
public struct UiInput: Sendable, Equatable {
  public let fence: UiFenceRef
  public let name: String
  public let value: JSON
  public let client: String
  /// Rises by one per input of the client.
  public let n: Int

  var json: JSON {
    var fields = fence.json.object ?? [:]
    fields["name"] = .string(name)
    fields["value"] = value
    fields["client"] = .string(client)
    fields["n"] = .number(Double(n))
    return .object(fields)
  }
}

/// One change of the UI trees of a conversation.
public enum UiOp: Sendable, Equatable {
  case fence(e: Int, f: Int, meta: UiFenceMeta)
  case node(e: Int, f: Int, node: UiNode)
  case text(e: Int, f: Int, id: String, append: String)
  case kids(e: Int, f: Int, id: String, append: [String])
  case del(e: Int, f: Int, ids: [String])
  case live(e: Int, f: Int, live: UiLive)
  /// The fences from `from` on of entry `e` are gone.
  case drop(e: Int, from: Int)
  /// Every entry from `from` on is gone.
  case cut(from: Int)
  /// A known op that this app cannot read: its fence waits for the next `sync`.
  case bad(e: Int, f: Int)
  /// An op of a newer host. It is skipped.
  case unknown

  public init(_ json: JSON) {
    let kind = json.op.string
    if kind == "cut" {
      self = json.from.int.map { .cut(from: $0) } ?? .unknown
      return
    }
    guard let e = json.e.int else {
      self = .unknown
      return
    }
    if kind == "drop" {
      self = json.from.int.map { .drop(e: e, from: $0) } ?? .unknown
      return
    }
    guard let f = json.f.int else {
      self = .unknown
      return
    }
    let op: UiOp? =
      switch kind {
      case "fence": UiFenceMeta(json.meta).map { .fence(e: e, f: f, meta: $0) }
      case "node": UiNode(json.node).map { .node(e: e, f: f, node: $0) }
      case "text": json.id.string.map { .text(e: e, f: f, id: $0, append: json.append.string ?? "") }
      case "kids": json.id.string.map { .kids(e: e, f: f, id: $0, append: json.append.array.compactMap(\.string)) }
      case "del": .del(e: e, f: f, ids: json.ids.array.compactMap(\.string))
      case "live": .live(e: e, f: f, live: UiLive(json.live))
      default: .unknown
      }
    self = op ?? .bad(e: e, f: f)
  }

  var fence: (e: Int, f: Int)? {
    switch self {
    case .fence(let e, let f, _), .node(let e, let f, _), .text(let e, let f, _, _), .kids(let e, let f, _, _),
      .del(let e, let f, _), .live(let e, let f, _), .bad(let e, let f):
      (e, f)
    case .drop, .cut, .unknown: nil
    }
  }
}

/// The UI trees of a conversation by entry, and the rules that change them.
struct UiTrees: Sendable, Equatable {
  struct Place: Hashable {
    var e: Int
    var f: Int
  }

  var entries: [Int: UiEntryState] = [:]
  /// Fences that took an op they could not apply. They come back with the next `sync`.
  private var lost: Set<Place> = []

  init() {}

  init(_ snapshot: JSON) {
    for entry in snapshot.array {
      guard let e = entry.e.int else { continue }
      var fences: [Int: UiFenceState] = [:]
      for fence in entry.fences.array {
        if let state = UiFenceState(fence) { fences[state.f] = state }
      }
      if !fences.isEmpty { entries[e] = UiEntryState(fences: fences.keys.sorted().compactMap { fences[$0] }) }
    }
  }

  /// The ops of one event, in order. Ids must resolve once the whole event is in: a new fence names its roots before
  /// their nodes come. The result is the entries that changed.
  @discardableResult
  mutating func apply(_ ops: [UiOp]) -> Set<Int> {
    var changed: Set<Int> = []
    var touched: Set<Place> = []
    for op in ops {
      switch op {
      case .unknown: continue
      case .cut(let from):
        let gone = entries.keys.filter { $0 >= from }
        for e in gone { entries[e] = nil }
        changed.formUnion(gone)
        lost = lost.filter { $0.e < from }
        continue
      case .drop(let e, let from):
        if var entry = entries[e] {
          entry.fences.removeAll { $0.f >= from }
          entries[e] = entry.fences.isEmpty ? nil : entry
          changed.insert(e)
        }
        lost = lost.filter { $0.e != e || $0.f < from }
        continue
      default: break
      }
      guard let (e, f) = op.fence else { continue }
      let place = Place(e: e, f: f)
      changed.insert(e)
      if lost.contains(place) { continue }
      touched.insert(place)
      if case .fence(_, _, let meta) = op {
        if let at = index(of: place) {
          entries[e]?.fences[at].meta = meta
        } else {
          var entry = entries[e] ?? UiEntryState()
          entry.fences.append(UiFenceState(f: f, meta: meta))
          entry.fences.sort { $0.f < $1.f }
          entries[e] = entry
        }
        continue
      }
      guard let at = index(of: place), var fence = entries[e]?.fences[at] else {
        lose(place)
        continue
      }
      switch op {
      case .node(_, _, let node): fence.nodes[node.id] = node
      case .text(_, _, let id, let append):
        guard let node = fence.nodes[id] else {
          lose(place)
          continue
        }
        fence.nodes[id] = node.adding(text: append)
      case .kids(_, _, let id, let append):
        guard let node = fence.nodes[id] else {
          lose(place)
          continue
        }
        fence.nodes[id] = node.adding(kids: append)
      case .del(_, _, let ids): for id in ids { fence.nodes[id] = nil }
      case .live(_, _, let live): fence.live = live
      default:
        lose(place)
        continue
      }
      entries[e]?.fences[at] = fence
    }
    for place in touched where !lost.contains(place) {
      guard let at = index(of: place), entries[place.e]?.fences[at].isWhole == false else { continue }
      lose(place)
    }
    return changed
  }

  /// A fence whose op did not apply. The rest of the event still applies to the other fences.
  private mutating func lose(_ place: Place) {
    lost.insert(place)
    guard var entry = entries[place.e] else { return }
    entry.fences.removeAll { $0.f == place.f }
    entries[place.e] = entry.fences.isEmpty ? nil : entry
  }

  private func index(of place: Place) -> Int? { entries[place.e]?.fences.firstIndex { $0.f == place.f } }

  /// The `ui` field of a `sync` with these trees.
  var snapshot: JSON {
    .array(
      entries.keys.sorted().compactMap { e in
        entries[e].map { ["e": .number(Double(e)), "fences": .array($0.fences.map(\.json))] }
      })
  }
}
