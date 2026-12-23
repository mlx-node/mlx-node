import PortatoKit
import SwiftUI

/// What matters now, and the ways to the lists of Personal.
struct TodaySheet: View {
  enum Place: Hashable { case messages, message(String), jobs, job(String), run(String), memory }

  let session: HostSession
  /// Goes to the message box of the page below.
  let ask: (PersonalSubject) -> Void
  @Environment(\.dismiss) private var dismiss
  @Environment(\.dynamicTypeSize) private var type
  @State private var path: [Place]
  @State private var actions: PersonalActions
  @State private var editing: PersonalJob?
  @State private var detent: PresentationDetent
  @State private var isFinishing = false

  init(session: HostSession, path: [Place], ask: @escaping (PersonalSubject) -> Void) {
    self.session = session
    self.ask = ask
    _path = State(initialValue: path)
    _actions = State(initialValue: PersonalActions(session: session))
    _detent = State(initialValue: path.isEmpty ? .medium : .large)
  }

  private var store: PersonalStore { session.personal }
  private var notice: Notice { actions.notice }

  var body: some View {
    NavigationStack(path: $path) {
      ScrollView {
        VStack(alignment: .leading, spacing: 24) {
          if let today = store.today { content(today) } else if store.failures[.today] == nil, session.link.isOnline {
            ProgressView().frame(maxWidth: .infinity).padding(40).accessibilityLabel("Loading today")
          }
          if let failure = store.failures[.today] {
            LoadProblem(title: "Today did not load", text: failure) { store.reload(.today) }
          }
          lists
        }
        .padding(20)
        .readableWidth()
      }
      .safeAreaInset(edge: .top, spacing: 0) { AwayLine(session: session) }
      .background(Theme.background)
      .motion(Motion.smooth, value: store.today)
      .navigationTitle("Today")
      .navigationBarTitleDisplayMode(.inline)
      .toolbar { close }
      .navigationDestination(for: Place.self) { place in
        destination(place)
          .safeAreaInset(edge: .top, spacing: 0) { AwayLine(session: session) }
          .background(Theme.background)
          .toolbar { close }
      }
    }
    .safeAreaInset(edge: .bottom, spacing: 0) {
      if notice.line != nil {
        NoticeRow(notice: notice).padding(.vertical, 10).padding(.horizontal, 8).background(Theme.background)
      }
    }
    .motion(Motion.smooth, value: notice.line)
    .foregroundStyle(Theme.foreground)
    .tint(Theme.foreground)
    .presentationDetents([.medium, .large], selection: $detent)
    .presentationDragIndicator(.visible)
    .sheet(item: $editing) { job in PlanEditor(session: session, subject: .job(job)) {} }
    .task { await store.use(.today) }
    .task { await store.lookAgain(.today) }
    .onChange(of: path) { if !path.isEmpty { detent = .large } }
    .onAppear {
      actions.ask = ask
      actions.edit = { editing = $0 }
      actions.openMessage = { path.append(.message($0)) }
      actions.openJob = { path.append(.job($0)) }
      actions.openRun = { path.append(.run($0)) }
    }
    .onDisappear { actions.disconnect() }
  }

  private var close: some ToolbarContent {
    ToolbarItem(placement: .topBarTrailing) { Button("Close", systemImage: "xmark") { dismiss() } }
  }

  @ViewBuilder private func destination(_ place: Place) -> some View {
    switch place {
    case .messages: MessagesPage(actions: actions)
    case .message(let id): MessagePage(id: id, actions: actions)
    case .jobs: JobsPage(actions: actions)
    case .job(let id): JobPage(id: id, actions: actions)
    case .run(let id): RunPage(id: id, actions: actions)
    case .memory: MemoryPage(actions: actions)
    }
  }

  // MARK: Today

  @ViewBuilder private func content(_ today: PersonalToday) -> some View {
    if let brief = today.brief {
      section("Brief") {
        row { path.append(.message(brief.id)) } label: {
          SideBySide {
            VStack(alignment: .leading, spacing: 6) {
              ForEach(Array(briefLines(brief).enumerated()), id: \.offset) { _, line in
                Text(line).lines(3)
              }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            time(PersonalWords.clock(brief.at))
          }
        }
      }
    }
    if !today.needs.isEmpty { needs(today) }
    if !today.comingUp.isEmpty {
      section("Coming up") {
        ForEach(Array(today.comingUp.enumerated()), id: \.offset) { index, item in
          if index > 0 { line }
          coming(item)
        }
      }
    }
    if today.watching > 0 {
      section("Watching") {
        row { path.append(.jobs) } label: {
          SideBySide {
            Text(Formats.counted(today.watching, "monitor", "monitors")).frame(maxWidth: .infinity, alignment: .leading)
            if let at = today.checkedAt { time("Looked \(PersonalWords.time(at))") }
          }
        }
      }
    }
    if today.brief == nil, today.needs.isEmpty, today.comingUp.isEmpty, today.watching == 0 {
      Text("Nothing needs you today.").font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
        .frame(maxWidth: .infinity).padding(.vertical, 24)
    }
  }

  private func briefLines(_ brief: PersonalMessage) -> [String] {
    let points = brief.points.map { PlainText.words($0.text) }
    return points.isEmpty ? [PersonalPhrases.plain(PlainText.words(brief.text))] : points
  }

  private func needs(_ today: PersonalToday) -> some View {
    let items = today.needs
    return VStack(alignment: .leading, spacing: 8) {
      GroupLabel(title: "Needs you · \(items.count)")
      VStack(spacing: 0) {
        ForEach(items) { item in
          if item.id != items.first?.id { line }
          row { open(item) } label: {
            Image(systemName: icon(item)).iconColumn(22)
              .foregroundStyle(item.kind == .problem ? Theme.warning : Theme.secondary).accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
              Text(title(item)).lines(3)
              let detail = detail(item)
              if !detail.isEmpty {
                Text(detail).font(.ui(.footnote)).foregroundStyle(Theme.secondary).lines(3)
              }
            }
            Spacer(minLength: 8)
            chevron
          }
        }
      }
      .card(radius: Theme.panelRadius)
      if today.closable.count > 1 { finish(today) }
    }
  }

  private func finish(_ today: PersonalToday) -> some View {
    let messages = today.closable
    return Button { isFinishing = true } label: {
      Text(today.hasQuestions ? "Mark all but the questions done" : "Mark all messages done")
        .font(.ui(.footnote, .medium)).frame(maxWidth: .infinity, minHeight: 44).contentShape(.rect)
    }
    .buttonStyle(.row)
    .disabled(!session.link.isOnline)
    // Nothing takes this back.
    .confirmationDialog(
      "Mark \(messages.count) messages done?", isPresented: $isFinishing, titleVisibility: .visible
    ) {
      Button("Mark done") { Task { await actions.finish(messages) } }
      Button("Cancel", role: .cancel) {}
    } message: {
      Text("You find them under Messages.")
    }
  }

  private func title(_ item: NeedItem) -> String {
    let title = PlainText.wordsLine(item.title)
    return switch item.kind {
    case .draft: "Turn on “\(title)”"
    case .change: "Change “\(title)”"
    case .message, .problem: title
    }
  }

  private func detail(_ item: NeedItem) -> String {
    // For a new job the computer says its plan here, or why the plan cannot work.
    if let job = store.job(item.jobId), item.detail == job.when { return store.times().when(job) }
    // A reminder on time has no words of its own.
    if item.detail.isEmpty { return PersonalWords.line(PersonalWords.time(item.at)) }
    return item.kind == .message ? PersonalPhrases.plain(PlainText.words(item.detail)) : PlainText.words(item.detail)
  }

  private func icon(_ item: NeedItem) -> String {
    switch item.kind {
    case .draft, .change: PersonalWords.icon(store.job(item.jobId)?.kind ?? .routine)
    case .message: "bubble.left"
    case .problem: "exclamationmark.triangle"
    }
  }

  private func open(_ item: NeedItem) {
    if let message = item.messageId { path.append(.message(message)) } else if let job = item.jobId {
      path.append(.job(job))
    }
  }

  private func coming(_ item: ComingItem) -> some View {
    let label = HStack(alignment: .firstTextBaseline, spacing: 10) {
      Image(systemName: item.kind.map(PersonalWords.icon) ?? PersonalWords.icon(MessageKind.brief)).iconColumn(22)
        .foregroundStyle(Theme.secondary).accessibilityHidden(true)
      SideBySide {
        Text(PlainText.wordsLine(item.title)).lines(2).frame(maxWidth: .infinity, alignment: .leading)
        let at = item.messageId == nil ? store.times().planned(item.at) : PersonalWords.time(item.at)
        time(PersonalWords.line(at))
      }
    }
    return Group {
      if let message = item.messageId {
        row { path.append(.message(message)) } label: { label }
      } else if let job = item.jobId {
        row { path.append(.job(job)) } label: { label }
      } else {
        label.font(.ui(.subheadline)).padding(.horizontal, 12).padding(.vertical, 11).frame(minHeight: 48)
      }
    }
  }

  // MARK: Lists

  private var lists: some View {
    VStack(spacing: 0) {
      link("Messages", "tray", .messages)
      line
      link("Routines and monitors", "repeat", .jobs)
      line
      link("Memory", "note.text", .memory)
      line
      PauseMenu(actions: actions) { isPaused in
        HStack(alignment: .firstTextBaseline, spacing: 10) {
          Image(systemName: isPaused ? "play" : "pause").iconColumn(22).foregroundStyle(Theme.secondary)
            .accessibilityHidden(true)
          SideBySide {
            Text(isPaused ? "Resume" : "Pause").frame(maxWidth: .infinity, alignment: .leading)
            if isPaused { time(pausedWords) }
          }
        }
        .multilineTextAlignment(.leading)
        .font(.ui(.subheadline)).padding(.horizontal, 12).padding(.vertical, 11).frame(minHeight: 48).contentShape(.rect)
      }
      .buttonStyle(.row)
    }
    .card(radius: Theme.panelRadius)
  }

  private var pausedWords: String {
    guard let state = store.state, state.isPaused else { return "" }
    return state.pausedUntil.map { "Until \(store.times().planned($0))" } ?? "Paused"
  }

  private func link(_ title: String, _ icon: String, _ place: Place) -> some View {
    row { path.append(place) } label: {
      Image(systemName: icon).iconColumn(22).foregroundStyle(Theme.secondary).accessibilityHidden(true)
      Text(title)
      Spacer(minLength: 8)
      chevron
    }
  }

  // MARK: Parts

  private var line: some View { Theme.borderSubtle.frame(height: 1).padding(.leading, 44) }
  private var chevron: some View {
    Image(systemName: "chevron.right").font(.ui(.caption)).foregroundStyle(Theme.tertiary).accessibilityHidden(true)
  }
  private func time(_ text: String) -> some View {
    Text(text).font(.ui(.footnote)).foregroundStyle(Theme.tertiary).monospacedDigit()
      .multilineTextAlignment(type.isAccessibilitySize ? .leading : .trailing)
  }

  private func section(_ title: String, @ViewBuilder _ content: () -> some View) -> some View {
    VStack(alignment: .leading, spacing: 8) {
      GroupLabel(title: title)
      VStack(spacing: 0, content: content).card(radius: Theme.panelRadius)
    }
  }

  private func row(_ press: @escaping () -> Void, @ViewBuilder label: () -> some View) -> some View {
    Button(action: press) {
      HStack(alignment: .firstTextBaseline, spacing: 10, content: label)
        .font(.ui(.subheadline))
        .multilineTextAlignment(.leading)
        .padding(.horizontal, 12)
        .padding(.vertical, 11)
        .frame(maxWidth: .infinity, minHeight: 48, alignment: .leading)
        .contentShape(.rect)
    }
    .buttonStyle(.row)
  }
}
