import PortatoKit
import SwiftUI

/// One conversation: its rows, the open requests and the composer.
struct ConversationView: View {
  let session: HostSession
  let id: String
  let mode: ChatMode
  @Environment(\.horizontalSizeClass) private var width
  @Environment(Navigator.self) private var navigator
  @Environment(\.dynamicTypeSize) private var type
  @State private var context: ThreadContext
  @State private var edit = ConversationEdit()
  @State private var sheet: Sheet?
  @State private var isModelOpen = false
  /// How often a message went out from the page of a view.
  @State private var pageSends = 0
  @State private var heights = Heights(screen: 874, free: 700)

  private nonisolated struct Heights: Equatable {
    let screen: CGFloat
    /// Between the title bar and the home indicator or the keyboard.
    let free: CGFloat
  }
  private enum Sheet: Identifiable {
    case tool(Int), text(String), agent(String), rewind(Int)
    case activity, context
    var id: String {
      switch self {
      case .tool(let index): "tool:\(index)"
      case .text: "text"
      case .agent(let id): "agent:" + id
      case .rewind(let index): "rewind:\(index)"
      case .activity: "activity"
      case .context: "context"
      }
    }
  }

  init(session: HostSession, id: String, mode: ChatMode) {
    self.session = session
    self.id = id
    self.mode = mode
    _context = State(initialValue: ThreadContext(store: session.thread(id)))
  }

  private var store: ThreadStore { context.store }
  private var notice: Notice { context.notice }
  private var rules: HistoryRules { HistoryRules(state: store.state, session: session) }
  private var conversation: Conversation? {
    store.state.conversation ?? session.conversations(mode)?.first { $0.id == id }
  }

  var body: some View {
    content
      .background(Theme.background)
      .onGeometryChange(for: Heights.self) { geometry in
        let insets = geometry.safeAreaInsets
        return Heights(screen: insets.top + geometry.size.height + insets.bottom, free: geometry.size.height)
      } action: {
        heights = $0
      }
      .linkBanner(session)
      .navigationTitle(title)
      .navigationSubtitle(subtitle)
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        // A new button for a new width: an iPhone Duo that unfolds does not draw the old one again.
        if mode == .work { ToolbarItem(placement: .topBarTrailing) { activity.id(width) } }
        ToolbarItem(placement: .topBarTrailing) { menu }
      }
      .conversationEdit($edit, session: session) { _ in
        if navigator.page(mode) == .conversation(id) { navigator.open(.new, in: mode) }
      }
      .sheet(item: $sheet) { page($0) }
      .environment(\.gmail, session.state?.gmail)
      .task(id: id) { await store.follow() }
      .onChange(of: store.state.historyEnd) { _, end in
        if let line = end?.line { notice.say(line.text, line.tone) }
      }
      .onChange(of: store.state.rewindEnd) { _, end in if let end, let message = navigator.rewinding.removeValue(forKey: id) { finish(end, message) } }
      .onAppear(perform: connect)
      .onDisappear { context.disconnect() }
  }

  private func finish(_ end: RewindEnd, _ message: String) {
    if end.isDone, end.mode != .files { navigator.draft(id).giveBack(message) }
    // An open sheet says itself why a rewind failed.
    if end.isDone || sheet == nil { notice.say(end.line.text, end.line.tone) }
  }

  private func connect() {
    context.openTool = { sheet = .tool($0) }
    context.openAgent = { sheet = .agent($0) }
    context.selectText = { sheet = .text($0) }
    context.rewind = { rewind(to: $0) }
    context.fork = { fork(at: $0) }
    context.endTurn = { endTurn($0) }
    context.ui?.goToEnd = { pageSends += 1 }
  }

  @ViewBuilder private func page(_ sheet: Sheet) -> some View {
    switch sheet {
    case .tool(let index): ToolSheet(context: context, index: index, folder: conversation?.cwd)
    case .text(let text): SelectTextSheet(text: text)
    case .agent(let id): AgentSheet(store: store, childId: id)
    case .activity: ActivitySheet(context: context, folder: conversation?.cwd)
    case .context:
      ContextSheet(
        store: store, model: session.state?.model(conversation?.modelId), compactOff: rules.compact, compact: compact)
    case .rewind(let index):
      RewindSheet(store: store, entry: index, mode: mode) { navigator.rewinding[id] = $0 }
    }
  }

  // MARK: Actions

  private func rewind(to entry: Int) {
    if let off = rules.rewind(to: entry) { return notice.say(off) }
    sheet = .rewind(entry)
  }

  /// A copy up to the answer that holds `entry`, or the whole conversation.
  private func fork(at entry: Int? = nil) {
    if let off = rules.fork { return notice.say(off) }
    var prompt: Int?
    if let entry {
      switch HistoryRules.forkPoint(of: entry, in: store.state.entries) {
      case .prompt(let start): prompt = start
      case .whole: break
      case nil: return notice.say("The agent started this answer itself. Fork at an answer to a message of yours.")
      }
    }
    Task {
      notice.say("Forking…")
      await notice.run("Could not fork the conversation.") { () throws(RemoteError) in
        let copy = try await store.fork(at: prompt)
        notice.clear()
        // The person can be on another page by now.
        guard navigator.page(mode) == .conversation(id) else { return }
        navigator.open(.conversation(copy), in: mode)
      }
    }
  }

  private func compact() {
    if let off = rules.compact { return notice.say(off) }
    Task { await notice.run { () throws(RemoteError) in try await store.compact() } }
  }

  private func recap() {
    if let off = rules.recap { return notice.say(off) }
    Task { await notice.run("Could not write a recap.") { () throws(RemoteError) in try await store.recap() } }
  }

  private func run(_ command: Slash.AppCommand) {
    switch command {
    case .compact: compact()
    case .context: sheet = .context
    case .fork: fork()
    case .recap: recap()
    case .plan: navigator.draft(id).plan = true
    case .rewind:
      let entries = store.state.entries
      guard let last = HistoryRules.prompt(of: entries.count - 1, in: entries) else {
        return notice.say("Nothing to rewind yet.")
      }
      rewind(to: last)
    }
  }

  private func endTurn(_ action: Outcome.Action) {
    let isPlanning = mode == .work ? store.state.isPlanning : nil
    let message: ThreadStore.Sent
    switch action {
    case .pickModel: return isModelOpen = true
    case .goOn: message = ThreadStore.Sent(text: "continue", attachments: [], plan: isPlanning)
    case .sendAgain:
      let entries = store.state.entries
      guard let start = entries.lastIndex(where: \.startsTurn), case .user(let last) = entries[start].body else {
        return
      }
      let turn = entries[start...]
      let changedMode = turn.contains { if case .planMode = $0.body { true } else { false } }
      if let sent = store.sent(last.text) {
        message = sent
      } else if mode == .work, changedMode || !turn.contains(where: \.isFromAgent) {
        // Nothing here says whether the message asked for a plan first, and without that the agent could edit files.
        navigator.draft(id).giveBack(last.text)
        return notice.say("The message is in the message box. Check it and Plan first, then send it.")
      } else {
        message = ThreadStore.Sent(text: last.text, attachments: [], plan: isPlanning)
      }
    }
    Task {
      await notice.run { () throws(RemoteError) in
        try await store.send(message.text, attachments: message.attachments, plan: message.plan)
      }
    }
  }

  @ViewBuilder private var content: some View {
    if let gone = store.state.gone {
      ContentUnavailableView(
        gone == .deleted ? "This conversation was deleted." : "This conversation does not exist.",
        systemImage: "bubble.left.and.exclamationmark.bubble.right")
    } else if store.state.isLoaded {
      TranscriptView(session: session, context: context, toEnd: pageSends) {
        navigator.open(.conversation($0), in: mode)
      }
        // Outside the bar: the blur of a bar grows with the text that scrolls inside a card.
        .safeAreaInset(edge: .bottom, spacing: 0) {
          AskStack(session: session, store: store, room: room)
            .padding(.horizontal, 12)
            .readableWidth()
        }
        .safeAreaBar(edge: .bottom, spacing: 0) {
          ConversationBar(
            session: session, store: store, draft: navigator.draft(id), notice: notice, isModelOpen: $isModelOpen,
            openActivity: { sheet = .activity }, run: run)
        }
        #if DEBUG
          .onAppear { openDemo() }
        #endif
    } else {
      VStack(alignment: .leading, spacing: 16) {
        ForEach(0..<4, id: \.self) { index in
          Text(index.isMultiple(of: 2) ? "A short question" : "A longer answer that takes two lines of the screen here")
            .frame(maxWidth: .infinity, alignment: index.isMultiple(of: 2) ? .trailing : .leading)
        }
        Spacer()
      }
      .redacted(reason: .placeholder)
      .shimmer()
      .padding(20)
      .readableWidth()
      .accessibilityElement(children: .ignore)
      .accessibilityLabel("Loading the conversation")
    }
  }

  /// The most height a card may take: more with large text, less while the keyboard is open.
  private var room: CGFloat {
    let isLarge = type.isAccessibilitySize
    return min(heights.screen * (isLarge ? 0.75 : 0.55), heights.free - (isLarge ? 160 : 130))
  }

  private var title: String {
    let title = PlainText.oneLine(conversation?.title ?? "")
    return title.isEmpty ? "New conversation" : title
  }

  private var subtitle: String {
    guard let conversation else { return "" }
    if conversation.mode == .work { return conversation.folderName.map(PlainText.oneLine) ?? "No folder" }
    return session.state.modelName(conversation.modelId)
  }

  /// How many things run now.
  private var activity: some View {
    let state = store.state
    let count = state.running.count
    return Button {
      sheet = .activity
    } label: {
      Image(systemName: "waveform.path.ecg")
        .overlay(alignment: .topTrailing) {
          if count > 0 { CountBadge(count: count).offset(x: 9, y: -8) }
        }
    }
    .accessibilityLabel("Activity")
    .accessibilityValue(count > 0 ? "\(count) running" : "")
  }

  private var menu: some View {
    Menu("More", systemImage: "ellipsis") {
      if lastAnswer() != nil {
        Button("Copy last answer", systemImage: "square.on.square") {
          if let text = lastAnswer(withNewest: true, plain: true) { UIPasteboard.general.string = text }
        }
      }
      Section {
        item("Compact now", "rectangle.compress.vertical", "Summarize older messages", rules.compact, compact)
        item("Recap", "text.redaction", "Where things stand, in a few lines", rules.recap, recap)
        item("Fork", "arrow.triangle.branch", "Copy this conversation", rules.fork) { fork() }
        Button("Context", systemImage: "chart.bar") { sheet = .context }
      }
      if let conversation {
        Button("Rename", systemImage: "pencil") { edit.rename(conversation) }
        Button("Delete", systemImage: "trash", role: .destructive) { edit.deleting = conversation }
      }
    }
  }

  /// A menu row that says why it is off.
  private func item(
    _ title: String, _ icon: String, _ about: String, _ off: String?, _ action: @escaping () -> Void
  ) -> some View {
    Button(action: action) {
      Label(title, systemImage: icon)
      Text(off ?? about)
    }
    .disabled(off != nil)
  }

  #if DEBUG
    private func openDemo() {
      if let index = Demo.openTool { sheet = .tool(index) }
      switch Demo.screen {
      case "work-activity": sheet = .activity
      case "work-agent": sheet = .agent("c2")
      case "chat-context", "work-context": sheet = .context
      case "chat-rewind", "work-rewind": sheet = .rewind(0)
      case "work-slash": navigator.draft(id).text = "/"
      case "chat-attach":
        navigator.draft(id).attachments = [
          Attachment(.text(name: "lighthouse.md", text: String(repeating: "The lamp turned. ", count: 120))),
          Attachment(.folder(name: "drafts", path: "/Users/mia/Documents/drafts")),
        ]
      case "work-upload":
        let file = "/Users/mia/Portato/Uploads/watering.mov", size = 84_300_000
        navigator.draft(id).text = "Cut the first ten seconds of both"
        navigator.draft(id).attachments = [
          Attachment(.upload(Upload(name: "watering.mov", bytes: size, sent: size, state: .done(path: file)))),
          Attachment(.upload(Upload(name: "IMG_2041.mov", bytes: 212_600_000, sent: 89_300_000, state: .sending))),
        ]
      case "chat-upload":
        let file = URL.temporaryDirectory.appending(path: "clip.mp4")
        try? Data(count: 41_000_000).write(to: file)
        let draft = navigator.draft(id)
        draft.text = "What happens in this video?"
        Task { if let item = try? await Attachment.read(file, seesImages: true) { draft.attachments = [item] } }
      default: break
      }
    }
  #endif

  private func lastAnswer(withNewest: Bool = false, plain: Bool = false) -> String? {
    let start = store.state.entries.lastIndex(where: \.startsTurn) ?? 0
    let texts = store.state.entries.enumerated().dropFirst(start).compactMap { index, entry -> String? in
      guard case .assistant(let text) = entry.body, !text.allSatisfy(\.isWhitespace) else { return nil }
      let words = withNewest ? store.words(of: index) ?? text : text
      guard plain else { return words }
      let kept = UiSource.strip(words)
      return kept.allSatisfy(\.isWhitespace) ? nil : kept
    }
    return texts.isEmpty ? nil : texts.joined(separator: "\n\n")
  }
}

/// A number on a bar button, drawn and not a text: a folded iPhone Duo keeps only buttons without text in its side bar.
/// A button that gets a text later does not find its new place and covers the page.
private struct CountBadge: View {
  let count: Int

  var body: some View {
    Canvas { context, size in
      context.fill(Capsule().path(in: CGRect(origin: .zero, size: size)), with: .color(Theme.accentStrong))
      let number = Text("\(count)").font(.ui(.caption2, .medium)).monospacedDigit().foregroundStyle(Theme.background)
      context.draw(number, at: CGPoint(x: size.width / 2, y: size.height / 2))
    }
    .frame(width: count > 9 ? 22 : 16, height: 16)
    .dynamicTypeSize(.large)
  }
}
