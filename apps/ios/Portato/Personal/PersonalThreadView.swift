import PortatoKit
import SwiftUI

/// What one visit of the page holds: the contexts of its parts, and the actions of its cards.
final class PersonalPage {
  let actions: PersonalActions
  var openTool: (_ session: String, _ index: Int) -> Void = { _, _ in }
  var selectText: (String) -> Void = { _ in }
  var endTurn: (Outcome.Action) -> Void = { _ in }
  private var contexts: [String: ThreadContext] = [:]

  init(session: HostSession) { actions = PersonalActions(session: session) }

  func context(_ store: ThreadStore) -> ThreadContext {
    if let known = contexts[store.id], known.store === store { return known }
    let context = ThreadContext(store: store, personal: actions)
    context.openTool = { [weak self, id = store.id] in self?.openTool(id, $0) }
    context.selectText = { [weak self] in self?.selectText($0) }
    context.endTurn = { [weak self] in self?.endTurn($0) }
    contexts[store.id] = context
    return context
  }

  /// See ``ThreadContext/disconnect()``.
  func disconnect() {
    openTool = { _, _ in }
    selectText = { _ in }
    endTurn = { _ in }
    actions.disconnect()
  }
}

/// One line of the page: a row of a session, or a card or a line between the turns.
private struct PersonalLine: Identifiable, Equatable {
  enum ID: Hashable {
    case mark(String)
    case entry(session: String, TranscriptRow.Key)
  }
  enum Body: Equatable {
    case mark(PersonalRow.Body)
    /// `about`: what this message of the person answers.
    case entry(TranscriptRow, session: String, about: String?)
  }
  var id: ID
  var body: Body
  var isLive: Bool { if case .entry(let row, _, _) = body { row.isLive } else { false } }
  /// Only this and the lines above it are there before the person said anything.
  var isHello: Bool {
    switch body {
    case .mark(.card(let message)): message.kind == .hello
    case .mark: true
    case .entry: false
    }
  }
  private var call: PersonalCall? {
    if case .entry(let row, _, _) = body, case .record(let call) = row.kind { call } else { nil }
  }

  static func make(_ rows: [PersonalRow], _ store: PersonalStore) -> [PersonalLine] {
    let thread = store.thread
    var drawn: [String: [TranscriptRow]] = [:]
    var lines: [PersonalLine] = []
    for row in rows {
      guard case .turn(let session, let entries) = row.body else {
        lines.append(PersonalLine(id: .mark(row.id), body: .mark(row.body)))
        continue
      }
      guard let part = thread.store(of: session) else { continue }
      let all = drawn[session] ?? TranscriptRow.make(part.state, canAct: part === thread.live, mode: .personal)
      drawn[session] = all
      // What stands after the last entry belongs to the last turn.
      let end = entries.upperBound == part.state.entries.count ? Int.max : entries.upperBound
      for var row in all where row.id.index >= entries.lowerBound && row.id.index < end {
        // The model of Personal is a setting of the computer.
        if case .outcome(var outcome) = row.kind, outcome.action == .pickModel {
          outcome.action = nil
          row.kind = .outcome(outcome)
        }
        var about: String?
        if case .user = row.kind { about = thread.subject(of: row.id.index, in: session).flatMap { store.words(of: $0) } }
        lines.append(
          PersonalLine(id: .entry(session: session, row.id), body: .entry(row, session: session, about: about)))
      }
    }
    // Only one card of a job has buttons, in all that is on the page.
    let newest = PersonalCall.newest(lines.lazy.compactMap(\.call))
    for index in lines.indices {
      guard case .entry(var row, let session, let about) = lines[index].body, var call = lines[index].call,
        let job = call.head?.draft, newest[job] == call.call
      else { continue }
      call.isNewest = true
      row.kind = .record(call)
      lines[index].body = .entry(row, session: session, about: about)
    }
    return lines
  }
}

extension PersonalStore {
  /// The words of `message:<id>` or `job:<id>`, as above the message box.
  fileprivate func words(of subject: String) -> String? {
    let parts = subject.split(separator: ":", maxSplits: 1).map(String.init)
    guard parts.count == 2 else { return nil }
    let isJob = parts[0] == "job"
    let text = isJob ? job(parts[1])?.title : message(parts[1])?.subject
    let line = PlainText.wordsLine(text ?? "")
    return line.isEmpty ? nil : "\(isJob ? "Change" : "To"): \(line)"
  }
}

/// The one long conversation, with the cards of messages between its turns.
struct PersonalThreadView: View {
  let page: PersonalPage
  let draft: Draft
  /// Nothing covers the thread and somebody is there, so what is on the screen is read.
  let isSeen: Bool
  @Binding var isAtEnd: Bool
  /// The person moves the page with a finger.
  let touched: () -> Void
  let setReminder: (PersonalState.NotSet) -> Void
  @Environment(Navigator.self) private var navigator
  @Environment(\.accessibilityReduceMotion) private var reduce
  @State private var isGrowing = false

  private var actions: PersonalActions { page.actions }
  private var session: HostSession { actions.session }
  private var store: PersonalStore { actions.store }
  private var thread: PersonalThread { store.thread }

  var body: some View {
    let lines = PersonalLine.make(store.rows(), store)
    ScrollViewReader { scroll in
      Group {
        if thread.isEmpty, lines.allSatisfy(\.isHello) {
          ScrollView {
            LazyVStack(spacing: 0) {
              content(lines)
              if thread.isLoaded, session.link.isOnline { PersonalStarters(draft: draft) }
            }
            .padding(.horizontal, 16)
            .padding(.bottom, 16)
            .readableWidth()
          }
          .scrollDismissesKeyboard(.interactively)
          .onAppear { isAtEnd = true }
        } else {
          EndScroll(
            rows: lines.last?.id.hashValue ?? 0, isRunning: thread.live?.state.turn != nil,
            isGrowing: lines.last?.isLive ?? false, growsUp: isGrowing, atEnd: { isAtEnd = $0 }, toEnd: store.sends
          ) {
            content(lines)
          }
        }
      }
      .onScrollPhaseChange { _, phase in if phase == .tracking || phase == .interacting { touched() } }
      .onChange(of: store.arrived) { _, new in say(new) }
      .task(id: navigator.opened) {
        guard let opened = navigator.opened else { return }
        await show(opened, scroll)
        if !Task.isCancelled { navigator.opened = nil }
      }
    }
  }

  @ViewBuilder private func content(_ lines: [PersonalLine]) -> some View {
    if store.hasEarlier { earlier }
    if let text = store.failures[.thread] {
      LoadProblem(title: "The conversation did not load", text: text) { store.reload(.thread) }.padding(.top, 12)
    } else if let text = store.failures[.messages] {
      LoadProblem(title: "The messages did not load", text: text) { store.reload(.messages) }.padding(.top, 12)
    } else if !thread.isLoaded, session.tellsLinkIsDown {
      // This phone keeps the messages, but not what was said.
      NoteLine(text: "Your conversation shows when \(session.host.name) is connected again.").padding(.top, 12)
    }
    ForEach(lines) { line in
      switch line.body {
      case .mark(let body): mark(body)
      case .entry(let row, let id, let about): if let part = thread.store(of: id) { entry(row, part, about) }
      }
    }
    if let live = thread.live {
      PendingRow(store: live, session: session)
      ForEach(live.state.notices) { notice in
        if let text = notice.text {
          ProblemLine(text: text, tone: notice.isDanger ? .danger : .warning).padding(.top, 14)
        }
      }
    }
    if let notSet = store.notSet, thread.live?.state.turn == nil {
      NotSetRow(text: notSet.text) {
        setReminder(notSet)
      } saveNote: {
        await save(notSet)
      }
      .padding(.top, 14)
    }
    EngineOffCard(session: session).padding(.top, 24)
  }

  private func entry(_ row: TranscriptRow, _ part: ThreadStore, _ about: String?) -> some View {
    let context = page.context(part)
    return VStack(alignment: .trailing, spacing: 0) {
      if let about {
        Label(about, systemImage: "arrowshape.turn.up.left").lineLimit(1)
          .font(.ui(.caption)).foregroundStyle(Theme.tertiary).padding(.top, 24).padding(.bottom, -16)
      }
      TranscriptRowView(row: row, folder: nil, context: context).equatable()
    }
    .onAppear { if part === thread.live { context.loaded(part.state.entries.count) } }
  }

  // MARK: Lines between the turns

  @ViewBuilder private func mark(_ body: PersonalRow.Body) -> some View {
    switch body {
    case .day(let day):
      QuietRow(text: QuietText(text: PersonalWords.line(PersonalWords.day(day)), isRule: true)).padding(.top, 24)
    case .fresh(let files):
      let names = files.map(PlainText.wordsLine).joined(separator: ", ")
      let detail = files.isEmpty ? nil : "No longer open: \(names). Attach a file again to ask about it."
      QuietRow(text: QuietText(text: "\(PersonalWords.name(store.state)) starts fresh here", detail: detail))
        .padding(.top, 24)
    case .news(let since):
      HStack(spacing: 12) {
        Theme.accentStrong.frame(height: 1)
        Text(news(since)).font(.ui(.footnote, .medium)).layoutPriority(1)
        Theme.accentStrong.frame(height: 1)
      }
      .padding(.top, 24)
      .accessibilityElement(children: .combine)
      .accessibilityAddTraits(.isHeader)
    case .card(let message):
      MessageCard(message: message, actions: actions).padding(.top, 14)
        .modifier(ReadOnScreen(id: message.id, store: store, isSeen: isSeen))
    case .turn: EmptyView()
    }
  }

  private func news(_ since: Date?) -> String {
    guard let since else { return "New" }
    return "New since \(Calendar.current.isDateInToday(since) ? PersonalWords.clock(since) : PersonalWords.day(since))"
  }

  private var earlier: some View {
    AsyncButton {
      isGrowing = true
      let isLoaded = await actions.notice.run("Earlier messages did not load.") { [store] () throws(RemoteError) in
        try await store.showEarlier()
      }
      if isLoaded { AccessibilityNotification.Announcement("Earlier messages loaded").post() }
      // The rows get their heights in the next frames.
      try? await Task.sleep(for: .milliseconds(400))
      isGrowing = false
    } label: {
      Text("Show earlier").font(.ui(.footnote, .medium)).foregroundStyle(Theme.secondary)
        .frame(maxWidth: .infinity, minHeight: 44).contentShape(.rect)
    }
    .buttonStyle(.row)
    .disabled(!session.link.isOnline)
  }

  // MARK: Actions

  /// The cards that came while the page is open. VoiceOver stops one sentence for the next, so many have only a number.
  private func say(_ cards: [PersonalMessage]) {
    guard isSeen, let card = cards.last else { return }
    let words = [PlainText.wordsLine(card.title), PersonalPhrases.plain(PlainText.words(card.text))]
      .filter { !$0.isEmpty }.joined(separator: ". ")
    AccessibilityNotification.Announcement(
      cards.count > 1 ? "\(cards.count) new messages" : "\(PersonalWords.name(card.kind)): \(words)"
    ).post()
  }

  /// The card of a notification that the person opened, or its own page when the thread does not show it. The messages of
  /// a night begin at the line "New".
  private func show(_ opened: Navigator.Opened, _ scroll: ScrollViewProxy) async {
    guard opened.message != nil || opened.isNews else { return }
    let row = opened.message.map { "card:\($0)" } ?? "news"
    // The list and the thread can be on their way.
    for _ in 0..<15 where !Task.isCancelled {
      if store.rows().contains(where: { $0.id == row }), thread.isLoaded || !session.link.isOnline { break }
      try? await Task.sleep(for: .milliseconds(200))
    }
    guard !Task.isCancelled else { return }
    if store.rows().contains(where: { $0.id == row }) {
      try? await Task.sleep(for: .milliseconds(200))
      withAnimation(Motion.pick(Motion.smooth, reduce: reduce)) {
        scroll.scrollTo(PersonalLine.ID.mark(row), anchor: opened.isNews ? .top : .center)
      }
    } else if let message = opened.message {
      actions.openMessage(message)
    }
  }

  private func save(_ notSet: PersonalState.NotSet) async {
    let isSaved = await actions.notice.run("The note was not saved.") { [store] () throws(RemoteError) in
      try await store.add(note: notSet.text.prefix(utf16: MemoryPage.maxText), .fact)
    }
    guard isSaved else { return }
    store.settle(notSet.at)
    actions.notice.say("Saved as a note.", .success)
  }
}

/// A card that stayed on the screen for a moment is read.
private struct ReadOnScreen: ViewModifier {
  let id: String
  let store: PersonalStore
  let isSeen: Bool
  @Environment(\.scenePhase) private var phase
  @State private var isVisible = false

  func body(content: Content) -> some View {
    let isRead = isVisible && isSeen && phase == .active && store.isUnread(id)
    content
      // A large text can make a card much taller than the screen.
      .onScrollVisibilityChange(threshold: 0.2) { isVisible = $0 }
      .task(id: isRead) {
        guard isRead else { return }
        try? await Task.sleep(for: .seconds(1))
        if !Task.isCancelled { store.markRead([id]) }
      }
  }
}
