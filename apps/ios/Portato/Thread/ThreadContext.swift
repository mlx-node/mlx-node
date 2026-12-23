import PortatoKit
import SwiftUI

/// What the rows of one open conversation share. It is not observed, so a token redraws only its own row.
final class ThreadContext {
  let store: ThreadStore
  /// The child session of an agent whose own transcript this is; nil for the conversation.
  let agent: String?
  /// Rewind and Fork work here.
  var canBranch: Bool { agent == nil && personal == nil }
  /// The page of Personal, for the rows of its tools.
  let personal: PersonalActions?
  let markdown = MarkdownCache()
  let notice = Notice()
  /// Nil in Personal and in an agent's own transcript: their views stay code.
  let ui: UiAct?
  var openTool: (Int) -> Void = { _ in }
  var openAgent: (String) -> Void = { _ in }
  var selectText: (String) -> Void = { _ in }
  var rewind: (Int) -> Void = { _ in }
  var fork: (Int) -> Void = { _ in }
  var endTurn: (Outcome.Action) -> Void = { _ in }
  /// Rows at or after this entry came while the conversation was on screen.
  private var firstNew: Int?

  init(store: ThreadStore, agent: String? = nil, personal: PersonalActions? = nil) {
    self.store = store
    self.agent = agent
    self.personal = personal
    ui = agent == nil && store.hasViews ? UiAct(store: store, notice: notice) : nil
  }

  /// The actions hold the page, and the page holds this context. A page that goes away must take them back, or both
  /// stay in memory with the whole conversation.
  func disconnect() {
    openTool = { _ in }
    openAgent = { _ in }
    selectText = { _ in }
    rewind = { _ in }
    fork = { _ in }
    endTurn = { _ in }
    ui?.goToEnd = {}
  }

  var entries: [TranscriptEntry] { agent.map { store.feeds[$0]?.entries ?? [] } ?? store.state.entries }
  /// The text of a row with its newest words. Only a row that grows may read it.
  func words(_ entry: Int) -> String? { store.words(of: entry, agent: agent) }
  var isBusy: Bool { agent.map { store.feeds[$0]?.phase == .live } ?? store.state.isBusy }

  func loaded(_ count: Int) { if firstNew == nil { firstNew = count } }

  /// The person saw the first `count` rows already: a message shows before the transcript has it.
  func shown(_ count: Int) { firstNew = max(firstNew ?? 0, count) }

  /// Send again keeps the files of a message that this phone sent and still holds.
  func withFiles(_ outcome: Outcome) -> Outcome {
    guard case .sendAgain(true) = outcome.action,
      case .user(let message) = entries.last(where: \.startsTurn)?.body,
      store.sent(message.text)?.attachments.count == message.attachments.count
    else { return outcome }
    var kept = outcome
    kept.action = .sendAgain(losesFiles: false)
    return kept
  }

  /// True once for a row that came while the person looked.
  func arrives(_ key: TranscriptRow.Key) -> Bool {
    guard let firstNew, key.index >= firstNew else { return false }
    self.firstNew = key.index + 1
    return true
  }
}

private struct Arrival: ViewModifier {
  @Environment(\.accessibilityReduceMotion) private var reduce
  @State private var offset: CGFloat = 0
  @State private var opacity = 1.0
  let key: TranscriptRow.Key
  let context: ThreadContext

  func body(content: Content) -> some View {
    content.offset(y: offset).opacity(opacity).onAppear {
      guard context.arrives(key) else { return }
      offset = reduce ? 0 : 8
      opacity = 0
      withAnimation(Motion.pick(Motion.smooth, reduce: reduce)) {
        offset = 0
        opacity = 1
      }
    }
  }
}

/// One row. It is equal while its data is equal, so an unchanged row does not draw again.
struct TranscriptRowView: View, Equatable {
  let row: TranscriptRow
  let folder: String?
  let context: ThreadContext

  static func == (a: TranscriptRowView, b: TranscriptRowView) -> Bool {
    a.row == b.row && a.folder == b.folder && a.context === b.context
  }

  var body: some View {
    content
      .frame(maxWidth: .infinity, alignment: .leading)
      .padding(.top, topSpace)
      .modifier(Arrival(key: row.id, context: context))
  }

  private var topSpace: CGFloat {
    switch row.kind {
    case .user: 24
    case .assistant: 14
    default: 12
    }
  }

  @ViewBuilder private var content: some View {
    switch row.kind {
    case .user(let message): UserRow(message: message, index: row.id.index, context: context)
    case .assistant(let text):
      AssistantRow(stored: text, isLive: row.isLive, index: row.id.index, context: context)
    case .thinking(let text, let seconds):
      ThinkingRow(stored: text, seconds: seconds, isLive: row.isLive, index: row.id.index, context: context)
    case .tools(let tools):
      VStack(alignment: .leading, spacing: 8) {
        ToolCard(tools: tools, isOver: row.isOver, folder: folder, inPersonal: context.personal != nil) {
          context.openTool($0)
        }
        ReadPictures(tools: tools, context: context)
      }
    case .plan(let steps, let isNewest): PlanStepsCard(steps: steps, isNewest: isNewest, isOver: row.isOver)
    case .subagent(let agent): SubagentCard(agent: agent, isOver: row.isOver) { context.openAgent(agent.id) }
    case .workflow(let run): WorkflowCard(run: run, context: context, index: row.id.index)
    case .quiet(let text): QuietRow(text: text)
    case .outcome(let outcome): OutcomeRow(outcome: context.withFiles(outcome)) { context.endTurn($0) }
    case .mail(let mail): MailCard(mail: mail, context: context)
    case .record(let call): if let personal = context.personal { RecordRow(call: call, actions: personal) }
    }
  }
}
