import PortatoKit
import SwiftUI

/// The queue, the last error and the composer of a conversation.
struct ConversationBar: View {
  let session: HostSession
  let store: ThreadStore
  let draft: Draft
  let notice: Notice
  @Binding var isModelOpen: Bool
  let openActivity: () -> Void
  /// Runs one of the app's own commands.
  let run: (Slash.AppCommand) -> Void
  @Environment(Portato.self) private var portato
  @State private var isModeOpen = false
  @State private var pick = ModelPick()
  @State private var queued: QueuedMessage?
  @State private var failures = 0

  private var state: ThreadState { store.state }
  private var mode: ChatMode { state.conversation?.mode ?? .chat }
  /// The pick shows here at once too.
  private var modelId: String? { pick.model.value ?? state.conversation?.modelId }
  private var model: ChatModel? { session.state?.model(modelId) }
  /// A question or a permission of the conversation's own agent waits, so it will not read a message now.
  private var isWaiting: Bool {
    state.interactions.contains { item in
      guard item.from == nil else { return false }
      switch item.body {
      case .permission, .question, .plan: return true
      default: return false
      }
    }
  }
  /// An answer or a compaction runs: a message waits for its end.
  private var isBusy: Bool { state.isBusy || state.isCompacting }
  private var isPlanning: Bool { state.isPlanning }

  private var blocked: String? {
    if !session.link.isOnline { return "\(session.host.name) is not connected." }
    if isBusy, state.queue.items.count >= QueueState.max { return "5 messages wait. Remove one to queue more." }
    return nil
  }

  var body: some View {
    VStack(spacing: 8) {
      if let goal = state.goal { GoalStrip(goal: goal, store: store, notice: notice, open: openActivity) }
      if !state.queue.items.isEmpty {
        QueueRows(
          store: store, queue: state.queue, mode: mode, isAnswering: state.turn?.phase == .running, notice: notice
        ) { queued = $0 }
      }
      NoticeRow(notice: notice)
      NotificationOffer(push: portato.push, host: session.id)
      if isBusy, blocked != nil, session.link.isOnline, !draft.isEmpty, let blocked {
        ProblemLine(text: blocked, tone: .warning).padding(.horizontal, 12)
      }
      composer
    }
    .padding(.horizontal, 12)
    .padding(.vertical, 8)
    .readableWidth()
    .motion(Motion.smooth, value: notice.line)
    .motion(Motion.smooth, value: state.goal == nil)
    .motion(Motion.smooth, value: state.queue.items.map(\.id))
    .sensoryFeedback(.error, trigger: failures)
    .modelSheet(
      isPresented: $isModelOpen,
      ModelSheet(
        pick: pick, state: session.state, modelId: state.conversation?.modelId, thinking: state.conversation?.thinking,
        off: HistoryRules(state: state, session: session).model,
        pickModel: { id in await picked { () throws(RemoteError) in try await store.setModel(id) } },
        pickThinking: { level in await picked { () throws(RemoteError) in try await store.setThinking(level) } })
    )
    .sheet(item: $queued) { item in
      QueueEdit(store: store, item: item, giveBack: { draft.giveBack($0) }, notice: notice)
    }
    .sheet(isPresented: $isModeOpen) {
      if let conversation = state.conversation {
        let temp = session.state?.tempFolder(for: conversation.cwd)
        PermissionSheet(
          current: conversation.permissionMode, folderName: conversation.folderName, hostName: session.host.name,
          temp: temp, startMode: session.state?.permissionDefault ?? .ask, hasHooks: conversation.userHooks,
          open: state.interactions, rules: (store, conversation.neverRules)
        ) { mode in
          await result { () throws(RemoteError) in try await store.setPermissionMode(mode, temp: temp) }
        }
      }
    }
    #if DEBUG
      .onAppear {
        if Demo.screen.hasPrefix("work-model") { isModelOpen = true }
        isModeOpen = Demo.screen == "work-mode"
      }
    #endif
  }

  private var composer: some View {
    Composer(
      session: session, placeholder: placeholder, mode: mode, draft: draft, takesImages: model?.takesImages ?? false,
      isPlanning: isPlanning, isBusy: isBusy, isStopping: state.turn?.phase == .cancelling, isDimmed: isWaiting,
      blocked: blocked, appCommands: Slash.AppCommand.allCases.filter { $0 != .plan || mode == .work },
      agentCommands: state.commands, run: run, send: send, stop: stop
    ) {
      ModelPill(
        name: session.state.modelName(modelId), modelId: modelId,
        level: model?.level(pick.level.value ?? state.conversation?.thinking)
      ) { isModelOpen = true }
      if mode == .work, let permission = state.conversation?.permissionMode {
        ModePill(mode: permission) { isModeOpen = true }
      }
    }
  }

  private var placeholder: String {
    if isWaiting { return "Answer on the card above…" }
    if mode == .work, state.conversation?.permissionMode == .bypass { return "Reply. Bypass is on." }
    return mode == .work ? "Give the agent a task" : "Message"
  }

  private func result(_ action: () async throws(RemoteError) -> Void) async -> String? {
    do throws(RemoteError) {
      try await action()
      return nil
    } catch {
      return error.message
    }
  }

  /// The sheet shows the failure of a pick, unless it is closed.
  private func picked(_ action: () async throws(RemoteError) -> Void) async -> String? {
    let failure = await result(action)
    if let failure, !isModelOpen { notice.say(failure, .danger) }
    return failure
  }

  private func stop() async {
    if !(await notice.run { () throws(RemoteError) in try await store.stop() }) { failures += 1 }
  }

  private func send(_ kind: SendKind) async {
    let names = state.commands?.map(\.name)
    var sent = draft.take()
    switch Slash.read(sent.text, mode: mode, names: names) {
    case .text, .agent: break
    case .refused:
      failures += 1
      draft.giveBack(sent)
      return notice.say("No such command here.", .warning)
    case .app(.plan, let rest):
      sent = Draft.Sent(text: rest, attachments: sent.attachments, plan: true)
      if rest.isEmpty { return draft.giveBack(sent) }
    case .app(let command, _):
      draft.giveBack(Draft.Sent(text: "", attachments: sent.attachments, plan: sent.plan))
      return run(command)
    }
    notice.clear()
    // The answer must use the model that the composer shows.
    if let failure = await pick.arrived() {
      failures += 1
      draft.giveBack(sent)
      return notice.say(failure, .danger)
    }
    let isSent = await notice.run { () throws(RemoteError) in
      try await store.send(
        sent.text, attachments: sent.attachments, whenBusy: kind == .now ? .now : kind == .queue ? .queue : nil,
        // The host reads a message without the flag as "plan mode off".
        plan: mode == .work ? sent.plan ?? isPlanning : nil)
    }
    guard !isSent else {
      if !session.isDemo { portato.push.sentMessage() }
      return
    }
    failures += 1
    draft.giveBack(sent)
  }
}
