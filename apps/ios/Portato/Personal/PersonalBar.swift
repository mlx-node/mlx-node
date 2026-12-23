import PortatoKit
import SwiftUI

/// The queue, the last notice and the message box of Personal. The computer picks the session of each message.
struct PersonalBar: View {
  let actions: PersonalActions
  let draft: Draft
  let typed: () -> Void
  @Environment(Portato.self) private var portato
  @Environment(Navigator.self) private var navigator
  @State private var queued: QueuedMessage?
  @State private var failures = 0

  private var session: HostSession { actions.session }
  private var store: PersonalStore { actions.store }
  private var notice: Notice { actions.notice }
  private var live: ThreadStore? { store.thread.live }
  private var state: ThreadState? { live?.state }
  private var isBusy: Bool { state?.isBusy == true || state?.isCompacting == true }

  /// The model that takes the next message: the person's choice for Personal, the one of the live session, or the one
  /// that the computer starts with. A choice can be gone from the computer.
  private var model: ChatModel? {
    let ids = [store.modelId, state?.conversation?.modelId, session.state?.defaultModelId]
    return ids.lazy.compactMap { session.state?.model($0) }.first
  }

  private var blocked: String? {
    if !session.link.isOnline { return "\(session.host.name) is not connected." }
    if session.state?.inference == .stopped || session.state?.models.isEmpty == true {
      return "No model can answer now."
    }
    if isBusy, state?.queue.items.count ?? 0 >= QueueState.max { return "5 messages wait. Remove one to queue more." }
    return nil
  }

  var body: some View {
    VStack(spacing: 8) {
      if let live, !live.state.queue.items.isEmpty {
        QueueRows(
          store: live, queue: live.state.queue, mode: .personal, isAnswering: live.state.turn?.phase == .running,
          notice: notice
        ) { queued = $0 }
      }
      if let item = store.unsent.first { unsent(item).transition(.opacity) }
      NoticeRow(notice: notice)
      NotificationOffer(
        push: portato.push, host: session.id,
        text: "Get a notification when a reminder is due or an answer is ready? It shows the words of the message.")
      if session.link.isOnline, !draft.isEmpty, let blocked {
        ProblemLine(text: blocked, tone: .warning).padding(.horizontal, 12)
      }
      if let subject = store.subject { strip(subject).transition(.opacity) }
      Composer(
        session: session, placeholder: "Message \(PersonalWords.name(store.state))…", mode: .personal, draft: draft,
        takesImages: model?.takesImages ?? false, isPlanning: false, isBusy: isBusy,
        isStopping: state?.turn?.phase == .cancelling, blocked: blocked, send: send, stop: stop
      ) {}
    }
    .padding(.horizontal, 12)
    .padding(.vertical, 8)
    .readableWidth()
    .motion(Motion.smooth, value: notice.line)
    .motion(Motion.smooth, value: store.subject)
    .motion(Motion.smooth, value: store.unsent.map(\.id))
    .motion(Motion.smooth, value: state?.queue.items.map(\.id))
    .sensoryFeedback(.error, trigger: failures)
    .onChange(of: draft.text) {
      store.typing()
      typed()
    }
    .sheet(item: $queued) { item in
      if let live { QueueEdit(store: live, item: item, giveBack: { draft.giveBack($0) }, notice: notice) }
    }
    .covers(queued != nil)
    .onChange(of: navigator.opened) { _, opened in if opened != nil { queued = nil } }
  }

  /// What the next message is about.
  private func strip(_ subject: PersonalSubject) -> some View {
    HStack(spacing: 0) {
      HStack(alignment: .firstTextBaseline, spacing: 8) {
        Image(systemName: "arrowshape.turn.up.left").foregroundStyle(Theme.secondary).accessibilityHidden(true)
        Text("\(subject.kind == .message ? "To" : "Change"): \(PlainText.wordsLine(subject.title))").lineLimit(2)
        Spacer(minLength: 0)
      }
      .padding(.vertical, 8)
      IconButton("Write about something else", icon: "xmark") { store.subject = nil }.foregroundStyle(Theme.secondary)
    }
    .font(.ui(.footnote))
    .padding(.leading, 14)
    .card(radius: Theme.panelRadius)
  }

  /// The oldest message that did not go. The next one shows when this one is away.
  private func unsent(_ item: PersonalStore.Unsent) -> some View {
    VStack(alignment: .leading, spacing: 4) {
      ProblemLine(text: notSent(item.draft))
      FlowLayout(spacing: 8) {
        AsyncButton("Try again") {
          if !(await notice.run { [store] () throws(RemoteError) in try await store.send(unsent: item) }) { failures += 1 }
        }
        .buttonStyle(.portato(.secondary, wide: false))
        .disabled(blocked != nil)
        Button("Discard") {
          store.discard(unsent: item.id)
          AccessibilityNotification.Announcement("Message discarded").post()
        }
        .buttonStyle(.portato(.plain, wide: false))
      }
    }
    .padding(.horizontal, 12)
    .accessibilityElement(children: .contain)
  }

  private func notSent(_ sent: Draft.Sent) -> String {
    let text = PlainText.wordsLine(sent.text)
    if text.isEmpty { return "\(Formats.counted(sent.attachments.count, "file was", "files were")) not sent." }
    return "“\(text.count > 40 ? "\(text.prefix(40).trimmingCharacters(in: .whitespaces))…" : text)” was not sent."
  }

  private func stop() async {
    guard let live else { return }
    if !(await notice.run { () throws(RemoteError) in try await live.stop() }) { failures += 1 }
  }

  /// A message that comes while an answer runs waits on the computer.
  private func send(_ kind: SendKind) async {
    let sent = draft.take(), subject = store.subject
    store.subject = nil
    notice.clear()
    let isSent = await notice.run { () throws(RemoteError) in
      try await store.send(sent.text, attachments: sent.attachments, pasted: sent.pasted, about: subject)
    }
    guard !isSent else {
      if !session.isDemo { portato.push.sentMessage() }
      return
    }
    failures += 1
    // The next message is in the box already: this one stays beside it.
    guard draft.isEmpty, store.subject == nil else { return store.keep(unsent: sent, about: subject) }
    draft.giveBack(sent)
    store.subject = subject
  }
}
