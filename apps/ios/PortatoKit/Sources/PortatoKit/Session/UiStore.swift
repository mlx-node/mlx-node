import Foundation
import Observation

/// The views that the host built from the `ui` fences of one conversation, by entry. They live beside the rows: a row
/// reads only the fences of its own entry, so a change of one view draws one row again.
@MainActor @Observable
public final class UiStore {
  /// What the host sent. ``fences(_:)`` adds the values that this phone set and the host did not confirm yet.
  public private(set) var entries: [Int: UiEntryState] = [:]
  /// It changes only when an entry gets its first fence or loses its last one.
  private var boxes: [Int: Box] = [:]

  @MainActor @Observable
  final class Box {
    var fences: [UiFenceState] = []
    /// An action on a fence that did not reach the host, by fence key.
    var problems: [String: String] = [:]
    /// Sent marks that came while the conversation was open: `<fence key> <node>`.
    var fresh: Set<String> = []
  }

  private struct EchoKey: Hashable {
    var fence: String
    var name: String
  }

  private struct Echo {
    var entry: Int
    var value: JSON
    /// The input that carried it; nil while it waits for the next frame.
    var n: Int?
  }

  /// This phone's name in `live.echo`.
  public let client = UUID().uuidString.lowercased()
  @ObservationIgnored private var trees = UiTrees()
  @ObservationIgnored private var echoes: [EchoKey: Echo] = [:]
  @ObservationIgnored private var waiting: [EchoKey: (fence: UiFenceRef, value: JSON)] = [:]
  @ObservationIgnored private var sentInputs = 0
  /// How many values the host refused, by fence key.
  @ObservationIgnored private var refused: [String: Int] = [:]
  @ObservationIgnored private var posting: String?
  @ObservationIgnored private var settling: [CheckedContinuation<Void, Never>] = []
  @ObservationIgnored private var pump: Task<Void, Never>?
  @ObservationIgnored private let clock: any Clock<Duration>
  @ObservationIgnored var post: @MainActor (UiInput) async throws(RemoteError) -> Void = { _ in }

  static let frame = Duration.milliseconds(16)
  /// An echo that the host did not confirm goes after this time.
  static let echoLife = Duration.seconds(5)
  static let checkLife = Duration.seconds(1.2)

  public init(clock: any Clock<Duration> = ContinuousClock()) {
    self.clock = clock
  }

  /// The fences of an entry, with the values that this phone set.
  public func fences(_ entry: Int) -> [UiFenceState] { boxes[entry]?.fences ?? [] }

  /// What the row of an entry draws; nil for an entry without views.
  public func row(_ entry: Int) -> UiRow? {
    guard let box = boxes[entry] else { return nil }
    return UiRow(entry: entry, fences: box.fences, problems: box.problems, fresh: box.fresh)
  }

  /// The fence as the host drew it, with those new values that no expression reads: what it says and what its controls
  /// show belong together.
  public func agreed(_ ref: UiFenceRef) -> UiFenceState? {
    guard var fence = entries[ref.entry]?.fences.first(where: { $0.meta.key == ref.key }) else { return nil }
    if let live = fence.live, let now = boxes[ref.entry]?.fences.first(where: { $0.meta.key == ref.key })?.live {
      let reads = Set(fence.meta.reads)
      fence.live = UiLive(
        values: live.values.merging(now.values.filter { !reads.contains($0.key) }) { $1 }, sent: live.sent,
        echo: live.echo)
    }
    return fence
  }

  /// Why the last action on a fence failed.
  public func problem(_ entry: Int, key: String) -> String? { boxes[entry]?.problems[key] }

  /// The `Button` or `Option` sent while the conversation was open, less than a moment ago.
  public func isFresh(_ entry: Int, key: String, node: String) -> Bool {
    boxes[entry]?.fresh.contains("\(key) \(node)") == true
  }

  /// The `ui` field of a `sync`. An absent field is a host that sends no views.
  public func reset(_ snapshot: JSON) {
    trees = UiTrees(snapshot)
    entries = trees.entries
    for box in boxes.values {
      box.problems = [:]
      box.fresh = []
    }
    show(Set(boxes.keys).union(entries.keys))
  }

  /// The `ui` field of an `ops` or `runs` event, after its transcript ops.
  public func apply(_ ops: [JSON]) {
    guard !ops.isEmpty else { return }
    let decoded = ops.map(UiOp.init)
    var before: [(entry: Int, key: String, sent: Set<String>)] = []
    for op in decoded {
      guard case .live(let e, let f, _) = op, let fence = entries[e]?.fences.first(where: { $0.f == f }),
        let key = fence.meta.key
      else { continue }
      before.append((e, key, Set(fence.live?.sent ?? [])))
    }
    let changed = trees.apply(decoded)
    entries = trees.entries
    for (key, echo) in echoes where waiting[key] == nil && changed.contains(echo.entry) {
      let fence = entries[echo.entry]?.fences.first { $0.meta.key == key.fence }
      if let n = echo.n, let applied = fence?.live?.echo[client], applied >= n { echoes[key] = nil }
    }
    show(changed)
    for old in before {
      let fence = entries[old.entry]?.fences.first { $0.meta.key == old.key }
      for node in fence?.live?.sent ?? [] where !old.sent.contains(node) { mark(old.entry, "\(old.key) \(node)") }
    }
  }

  /// A bound control moved. The value shows at once; the host gets at most one value a frame, and the last one.
  public func input(_ fence: UiFenceRef, name: String, value: JSON) {
    let key = EchoKey(fence: fence.key, name: name)
    echoes[key] = Echo(entry: fence.entry, value: value, n: echoes[key]?.n)
    waiting[key] = (fence, value)
    show([fence.entry])
    if pump == nil { pump = Task { await sendWaiting() } }
  }

  /// Waits until the host has every value that this phone set in the fence of `event`, so that a press reads them.
  /// Nil when the host refused one of them (it goes back), or the fence is gone, or its tree no longer offers the
  /// press; else the event with the fence's key now.
  public func settle(_ event: UiEvent) async -> UiEvent? {
    let before = refused[event.key, default: 0]
    while posting == event.key || echoes.keys.contains(where: { $0.fence == event.key }) {
      await withCheckedContinuation { settling.append($0) }
    }
    guard refused[event.key, default: 0] == before,
      let fence = entries[event.entry]?.fences.first(where: { $0.f == event.ordinal }), fence.allows(event)
    else { return nil }
    return UiEvent(
      entry: event.entry, ordinal: event.ordinal, key: fence.meta.key ?? event.key, node: event.node, kind: event.kind)
  }

  /// The message of a `Button` or an `Option` as the host drew it last.
  public func message(_ event: UiEvent) -> String? {
    entries[event.entry]?.fences.first { $0.f == event.ordinal }?.nodes[event.node]?.props["send"]?.string
  }

  /// A Try again or a send did not reach the host.
  func fail(_ fence: UiFenceRef, _ error: RemoteError) {
    boxes[fence.entry]?.problems[fence.key] = error.message
  }

  func clearProblem(_ fence: UiFenceRef) {
    if boxes[fence.entry]?.problems[fence.key] != nil { boxes[fence.entry]?.problems[fence.key] = nil }
  }

  private func sendWaiting() async {
    while let (key, item) = waiting.first {
      waiting[key] = nil
      sentInputs += 1
      let n = sentInputs
      echoes[key]?.n = n
      let input = UiInput(fence: item.fence, name: key.name, value: item.value, client: client, n: n)
      Task { [clock] in
        try? await clock.sleep(for: Self.echoLife)
        expire(key, n)
      }
      posting = key.fence
      do throws(RemoteError) {
        try await post(input)
        clearProblem(item.fence)
      } catch {
        refused[key.fence, default: 0] += 1
        if echoes[key]?.n == n, waiting[key] == nil { echoes[key] = nil }
        fail(item.fence, error)
      }
      posting = nil
      show([item.fence.entry])
      try? await clock.sleep(for: Self.frame)
    }
    pump = nil
  }

  private func expire(_ key: EchoKey, _ n: Int) {
    guard let echo = echoes[key], echo.n == n, waiting[key] == nil else { return }
    echoes[key] = nil
    show([echo.entry])
  }

  private func mark(_ entry: Int, _ id: String) {
    boxes[entry]?.fresh.insert(id)
    Task { [clock] in
      try? await clock.sleep(for: Self.checkLife)
      boxes[entry]?.fresh.remove(id)
    }
  }

  /// Puts the fences of these entries, with their echoes, where the rows read them.
  private func show(_ changed: Set<Int>) {
    for entry in changed {
      guard let state = entries[entry] else {
        if boxes[entry] != nil { boxes[entry] = nil }
        continue
      }
      var fences = state.fences
      for (key, echo) in echoes where echo.entry == entry {
        guard let at = fences.firstIndex(where: { $0.meta.key == key.fence }), let live = fences[at].live else {
          continue
        }
        var values = live.values
        values[key.name] = echo.value
        fences[at].live = UiLive(values: values, sent: live.sent, echo: live.echo)
      }
      if let box = boxes[entry] {
        if box.fences != fences { box.fences = fences }
      } else {
        let box = Box()
        box.fences = fences
        boxes[entry] = box
      }
    }
    let waiting = settling
    settling = []
    for press in waiting { press.resume() }
  }
}

/// The views of one entry as its row draws them.
public struct UiRow: Sendable, Equatable {
  public let entry: Int
  public let fences: [UiFenceState]
  /// Why the last action on a fence failed, by fence key.
  public let problems: [String: String]
  let fresh: Set<String>

  public init(entry: Int, fences: [UiFenceState], problems: [String: String] = [:], fresh: Set<String> = []) {
    (self.entry, self.fences, self.problems, self.fresh) = (entry, fences, problems, fresh)
  }

  /// The `Button` and `Option` nodes of a fence that sent less than a moment ago.
  public func fresh(_ key: String) -> Set<String> {
    let lead = key + " "
    return Set(fresh.compactMap { $0.hasPrefix(lead) ? String($0.dropFirst(lead.count)) : nil })
  }
}
