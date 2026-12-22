import PortatoKit
import SwiftUI

/// What the views of one conversation can do: send a message, set a value, build a view again.
final class UiAct {
  private let store: ThreadStore
  private let notice: Notice

  init(store: ThreadStore, notice: Notice) {
    self.store = store
    self.notice = notice
  }

  /// A `Button`, an `Option` or Fix: a message, queued while an answer runs.
  func send(_ text: String, _ event: UiEvent) {
    Task {
      await notice.run { () throws(RemoteError) in
        let state = store.state
        try await store.sendUi(text, event, plan: state.conversation?.mode == .work ? state.isPlanning : nil)
      }
    }
  }

  func input(_ fence: UiFenceRef, _ name: String, _ value: JSON) { store.ui.input(fence, name: name, value: value) }

  /// The failure shows on the fence.
  func pass(_ fence: UiFenceRef) async { try? await store.uiPass(fence) }
}

/// One node of a view with its kids, and the live state that only it reads, so that a change of one value draws only
/// the part that shows it.
struct UiPart: Equatable, Identifiable {
  let node: UiNode
  let kids: [UiPart]
  /// The value that an input binds.
  let value: JSON?
  let isSent: Bool
  let isFresh: Bool
  var id: String { node.id }

  static func tree(_ fence: UiFenceState, fresh: Set<String>) -> [UiPart] {
    var seen: Set<String> = []
    func part(_ id: String, _ depth: Int) -> UiPart? {
      guard depth < 64, let node = fence.nodes[id], !node.hidden, seen.insert(id).inserted else { return nil }
      return UiPart(
        node: node, kids: node.kids.compactMap { part($0, depth + 1) },
        value: node.string("bind").flatMap { fence.live?.values[$0] },
        isSent: fence.live?.sent.contains(id) == true, isFresh: fresh.contains(id))
    }
    return fence.meta.roots.compactMap { part($0, 0) }
  }

  /// The ids from the top down, in the order they are read.
  static func order(_ parts: [UiPart]) -> [String] { parts.flatMap { [$0.id] + order($0.kids) } }
}

/// Which parts a block drew already. The parts that come later enter one after the other.
final class UiArrivals {
  private var known: Set<String> = []
  private var delays: [String: Double] = [:]
  private var isStarted = false

  /// `enters`: the parts that are there at the first look enter too. The delays of a batch stay until the next one.
  func see(_ ids: [String], enters: Bool) {
    var batch: [String: Double] = [:]
    for id in ids where known.insert(id).inserted && (isStarted || enters) {
      batch[id] = Double(min(batch.count, 10)) * Motion.stagger
    }
    if !batch.isEmpty { delays = batch }
    isStarted = true
  }

  /// When a part of the newest batch enters; nil for one that is there already.
  func delay(_ id: String) -> Double? { delays[id] }
}

/// The `Details` that the person opened or closed. It stands over the parts, so a tab that comes back, or a row that
/// becomes a column, finds it.
@Observable
final class UiOpened {
  var rows: [String: Bool] = [:]
}

/// Everything a part needs besides its own data. Equal while the fence keeps its key and status.
struct UiScope: Equatable {
  /// Nil until the view settled: its inputs and buttons wait until then.
  let fence: UiFenceRef?
  let act: UiAct
  let arrivals: UiArrivals
  let opened: UiOpened

  static func == (a: UiScope, b: UiScope) -> Bool {
    a.fence == b.fence && a.act === b.act && a.arrivals === b.arrivals && a.opened === b.opened
  }
}

extension EnvironmentValues {
  /// The text of the fence around a part, for "Show source". Only a part that did not draw reads it.
  @Entry var uiSource = ""
}

/// A fence of an answer that the host built a view from.
struct UiBlock: Equatable {
  let fence: UiFenceState
  let entry: Int
  let language: String
  let text: String
  let problem: String?
  let fresh: Set<String>

  var ref: UiFenceRef? { fence.meta.key.map { UiFenceRef(entry: entry, ordinal: fence.f, key: $0) } }
}

/// A view in place of its fence: the parts, or the state of a view that is not there yet.
struct UiBlockView: View {
  let block: UiBlock
  let act: UiAct
  @State private var arrivals = UiArrivals()
  @State private var opened = UiOpened()

  static let fix = "Fix the broken view in your last answer."

  private enum Look { case nothing, parts, code, building, failed }

  private var look: Look {
    let meta = block.fence.meta
    let hasParts = !meta.roots.isEmpty
    switch (meta.kind, meta.status) {
    case (.inline, .broken), (.inline, .failed): return .code
    case (.inline, .waiting): return .nothing
    case (.inline, _): return hasParts ? .parts : .nothing
    case (.pass, .broken), (.pass, .failed): return .failed
    case (.pass, .waiting): return .building
    case (.pass, _): return hasParts ? .parts : .building
    }
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 10) {
      switch look {
      case .nothing: EmptyView()
      case .parts: parts.transition(.opacity)
      case .code: broken
      case .building: UiBuilding().transition(.opacity)
      case .failed: failed.transition(.opacity)
      }
      if let problem = block.problem { ProblemLine(text: problem).transition(.opacity) }
    }
    .motion(Motion.smooth, value: block.fence.nodes.count)
    .motion(Motion.smooth, value: look)
    .motion(Motion.smooth, value: block.problem)
    .environment(\.uiSource, block.text)
  }

  private var parts: some View {
    let parts = UiPart.tree(block.fence, fresh: block.fresh)
    arrivals.see(UiPart.order(parts), enters: block.fence.meta.status == .streaming)
    let scope = UiScope(
      fence: block.fence.meta.status == .settled ? block.ref : nil, act: act, arrivals: arrivals, opened: opened)
    return VStack(alignment: .leading, spacing: 12) { UiKids(parts: parts, scope: scope) }
  }

  private var broken: some View {
    VStack(alignment: .leading, spacing: 4) {
      CodeBlock(language: block.language, text: block.text)
      HStack(spacing: 8) {
        ProblemLine(text: "This view could not be drawn.", tone: .warning)
        Button("Fix") {
          act.send(
            Self.fix,
            UiEvent(entry: block.entry, ordinal: block.fence.f, key: block.fence.meta.key ?? "", node: "", kind: .fix))
        }
        .buttonStyle(.portato(.secondary, wide: false, scales: true))
      }
    }
  }

  private var failed: some View {
    UiNotice(text: "The view could not be built.", source: block.fence.meta.source ?? block.text) {
      if let ref = block.ref {
        AsyncButton("Try again") { await act.pass(ref) }
      }
    }
  }
}

/// The parts in their parent's layout. A `Group`, and a tag that this phone does not know, is only its kids.
struct UiKids: View {
  let parts: [UiPart]
  let scope: UiScope

  var body: some View { ForEach(parts) { UiPartView(part: $0, scope: scope) } }
}

struct UiPartView: View {
  let part: UiPart
  let scope: UiScope

  var body: some View {
    switch part.node.tag {
    case "Card": UiCard(part: part, scope: scope).arrives(part.id, scope)
    case "Stack": UiStack(part: part, scope: scope).arrives(part.id, scope)
    case "Columns": UiColumns(part: part, scope: scope).arrives(part.id, scope)
    case "Tabs": UiTabs(part: part, scope: scope).arrives(part.id, scope)
    case "Heading": UiHeading(node: part.node).arrives(part.id, scope)
    case "Text": UiText(node: part.node).arrives(part.id, scope)
    case "Stat": UiStat(node: part.node).arrives(part.id, scope)
    case "KeyValue": UiKeyValue(part: part, scope: scope).arrives(part.id, scope)
    case "Table": UiTable(part: part, scope: scope).arrives(part.id, scope)
    case "Chart":
      switch part.node.string("kind") {
      case "share": UiShare(node: part.node).arrives(part.id, scope)
      case "radar": UiRadar(node: part.node).arrives(part.id, scope)
      case "funnel": UiFunnel(node: part.node).arrives(part.id, scope)
      default: UiChart(node: part.node).arrives(part.id, scope)
      }
    case "Flow": UiFlow(node: part.node).arrives(part.id, scope)
    case "Rings": UiRings(part: part).arrives(part.id, scope)
    case "Timeline": UiTimeline(part: part, scope: scope).arrives(part.id, scope)
    case "Details": UiDetails(part: part, scope: scope).arrives(part.id, scope)
    case "Rating": UiRating(part: part, scope: scope).arrives(part.id, scope)
    case "Check": UiCheck(part: part, scope: scope).arrives(part.id, scope)
    case "DateField": UiDateField(part: part, scope: scope).arrives(part.id, scope)
    case "TimeField": UiTimeField(part: part, scope: scope).arrives(part.id, scope)
    case "Steps": UiSteps(part: part, scope: scope).arrives(part.id, scope)
    case "Diff": UiDiff(node: part.node).arrives(part.id, scope)
    case "Callout": UiCallout(node: part.node).arrives(part.id, scope)
    case "Badge": UiBadge(node: part.node).arrives(part.id, scope)
    case "Progress": UiProgress(node: part.node).arrives(part.id, scope)
    case "Choice": UiChoice(part: part, scope: scope).arrives(part.id, scope)
    case "Button": UiButton(part: part, scope: scope).arrives(part.id, scope)
    case "Slider": UiSlider(part: part, scope: scope).arrives(part.id, scope)
    case "Toggle": UiToggle(part: part, scope: scope).arrives(part.id, scope)
    case "Select": UiSelect(part: part, scope: scope).arrives(part.id, scope)
    case "Segmented": UiSegmented(part: part, scope: scope).arrives(part.id, scope)
    case "Input": UiInputField(part: part, scope: scope).arrives(part.id, scope)
    case "NumberField": UiNumberField(part: part, scope: scope).arrives(part.id, scope)
    case "Broken": UiBrokenPart().arrives(part.id, scope)
    default: UiKids(parts: part.kids, scope: scope)
    }
  }
}

private struct UiBrokenPart: View {
  @Environment(\.uiSource) private var source

  var body: some View { UiNotice(text: "This part could not be drawn.", source: source) { EmptyView() } }
}

/// A notice in `warning` with "Show source", which opens the text of the fence.
struct UiNotice<Action: View>: View {
  let text: String
  let source: String
  @ViewBuilder let action: Action
  @Environment(\.accessibilityReduceMotion) private var reduce
  @State private var isOpen = false

  var body: some View {
    VStack(alignment: .leading, spacing: 0) {
      ProblemLine(text: text, tone: .warning)
      HStack(spacing: 20) {
        action
        Button(isOpen ? "Hide source" : "Show source") {
          withAnimation(Motion.pick(Motion.smooth, reduce: reduce)) { isOpen.toggle() }
        }
        .accessibilityValue(isOpen ? "Open" : "Closed")
      }
      .buttonStyle(.plain)
      .font(.ui(.footnote, .medium))
      .foregroundStyle(Theme.foreground)
      .frame(minHeight: 44)
      .padding(.leading, 24)
      if isOpen { CodeBlock(language: "ui", text: source).transition(.opacity) }
    }
  }
}

/// The place of a view that the model asked for while it is being built.
private struct UiBuilding: View {
  var body: some View {
    Text("Building the view")
      .font(.ui(.subheadline))
      .foregroundStyle(Theme.secondary)
      .shimmer()
      .padding(16)
      .frame(maxWidth: .infinity, minHeight: 120, alignment: .topLeading)
      .card(radius: Theme.cardRadius)
  }
}

/// A part that comes while the answer streams: it fades in, rises 4 points and comes into focus.
private struct UiArrive: ViewModifier {
  let id: String
  let arrivals: UiArrivals
  @Environment(\.accessibilityReduceMotion) private var reduce
  @State private var isIn = true

  func body(content: Content) -> some View {
    content
      .opacity(isIn ? 1 : 0)
      .offset(y: isIn || reduce ? 0 : 4)
      .blur(radius: isIn || reduce ? 0 : 4)
      .environment(\.uiArrival, arrivals.delay(id))
      .onAppear {
        guard let delay = arrivals.delay(id) else { return }
        isIn = false
        withAnimation(reduce ? Motion.reduced : Motion.smooth.delay(delay)) { isIn = true }
      }
  }
}

extension View {
  func arrives(_ id: String, _ scope: UiScope) -> some View { modifier(UiArrive(id: id, arrivals: scope.arrivals)) }
}
