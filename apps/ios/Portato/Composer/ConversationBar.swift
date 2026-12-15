import PortatoKit
import SwiftUI

/// The queue, the last error and the composer of a conversation.
struct ConversationBar: View {
  let session: HostSession
  let store: ThreadStore
  let draft: Draft
  @State private var problem: String?
  @State private var isModelOpen = false
  @State private var isModeOpen = false
  @State private var failures = 0

  private var state: ThreadState { store.state }
  private var mode: ChatMode { state.conversation?.mode ?? .chat }
  private var model: ChatModel? { session.state?.model(state.conversation?.modelId) }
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
  private var isPlanning: Bool {
    for entry in state.entries.reversed() { if case .planMode(let isOn) = entry.body { return isOn } }
    return false
  }

  private var blocked: String? {
    if !session.link.isOnline { return "\(session.host.name) is not connected." }
    if state.isBusy, state.queue.items.count >= QueueState.max { return "5 messages wait. Remove one to queue more." }
    return nil
  }

  var body: some View {
    VStack(spacing: 8) {
      if !state.queue.items.isEmpty { QueueRows(store: store, queue: state.queue) { problem = $0 } }
      if let problem { ProblemLine(text: problem).padding(.horizontal, 12) }
      if state.isBusy, blocked != nil, session.link.isOnline, !draft.isEmpty, let blocked {
        ProblemLine(text: blocked, tone: .warning).padding(.horizontal, 12)
      }
      composer
    }
    .padding(.horizontal, 12)
    .padding(.vertical, 8)
    .readableWidth()
    .motion(Motion.smooth, value: problem)
    .motion(Motion.smooth, value: state.queue.items.map(\.id))
    .sensoryFeedback(.error, trigger: failures)
    .sheet(isPresented: $isModelOpen) {
      ModelSheet(
        state: session.state, modelId: state.conversation?.modelId, thinking: state.conversation?.thinking,
        pickModel: { id in await result { () throws(RemoteError) in try await store.setModel(id) } },
        pickThinking: { level in await result { () throws(RemoteError) in try await store.setThinking(level) } })
    }
    .sheet(isPresented: $isModeOpen) {
      if let conversation = state.conversation {
        let temp = session.state?.tempFolder(for: conversation.cwd)
        PermissionSheet(
          current: conversation.permissionMode, folderName: conversation.folderName, hostName: session.host.name,
          temp: temp, startMode: session.state?.permissionDefault ?? .ask, hasHooks: conversation.userHooks,
          open: state.interactions
        ) { mode in
          await result { () throws(RemoteError) in try await store.setPermissionMode(mode, temp: temp) }
        }
      }
    }
    #if DEBUG
      .onAppear {
        isModelOpen = Demo.screen == "work-model"
        isModeOpen = Demo.screen == "work-mode"
      }
    #endif
  }

  private var composer: some View {
    Composer(
      placeholder: placeholder, mode: mode, draft: draft, takesImages: model?.takesImages ?? false,
      isPlanning: isPlanning, isBusy: state.isBusy, isStopping: state.turn?.phase == .cancelling, isDimmed: isWaiting,
      blocked: blocked, send: send, stop: stop
    ) {
      PillButton(text: session.state.modelName(state.conversation?.modelId)) { isModelOpen = true }
        .accessibilityLabel("Model: \(session.state.modelName(state.conversation?.modelId))")
      if mode == .work, let permission = state.conversation?.permissionMode {
        PillButton(text: permission.name, icon: permission.icon, tone: permission.tone, chevron: false) {
          isModeOpen = true
        }
        .accessibilityLabel("Permission mode: \(permission.name)")
      }
      // The row has no place for both, and the model sheet has the level too.
      if !(draft.plan ?? isPlanning), let level = model?.level(state.conversation?.thinking) {
        PillButton(text: level.name, icon: "brain", chevron: false) { isModelOpen = true }
          .accessibilityLabel("Thinking: \(level.name)")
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

  private func stop() async {
    problem = await result { () throws(RemoteError) in try await store.stop() }
    if problem != nil { failures += 1 }
  }

  private func send(_ kind: SendKind) async {
    let (text, images, plan) = (draft.text, draft.images, draft.plan)
    draft.clear()
    problem = await result { () throws(RemoteError) in
      try await store.send(
        text, images: images, whenBusy: kind == .now ? .now : kind == .queue ? .queue : nil,
        // The host reads a message without the flag as "plan mode off".
        plan: mode == .work ? plan ?? isPlanning : nil)
    }
    guard problem != nil else { return }
    failures += 1
    draft.text = draft.text.isEmpty ? text : text + "\n" + draft.text
    draft.images = Array((images + draft.images).prefix(PreparedImage.maxPerMessage))
    if draft.plan == nil { draft.plan = plan }
  }
}
