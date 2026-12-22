import PortatoKit
import SwiftUI

/// Personal: one long conversation, with what it says by itself between the turns, and a sheet for today.
struct PersonalView: View {
  let session: HostSession
  @Environment(Navigator.self) private var navigator
  @Environment(\.dynamicTypeSize) private var type
  @Environment(\.scenePhase) private var phase
  @Environment(\.horizontalSizeClass) private var width
  @State private var page: PersonalPage
  @State private var sheet: Sheet?
  @State private var room = CardRoom()
  @State private var isTurningOff = false
  /// The end of the thread is on the screen.
  @State private var isAtEnd = true

  private enum Sheet: Identifiable {
    case tool(session: String, Int), text(String), today([TodaySheet.Place]), edit(PlanEditor.Subject), file(URL)
    var id: String {
      switch self {
      case .tool(let session, let index): "tool:\(session):\(index)"
      case .text: "text"
      case .today(let path): "today:\(path.hashValue)"
      case .edit: "edit"
      case .file: "file"
      }
    }
  }

  private enum Look: Equatable {
    case loading, tooOld, failed(String), broken(PersonalState.Problem), start, off, thread
  }

  init(session: HostSession) {
    self.session = session
    _page = State(initialValue: PersonalPage(session: session))
  }

  private var store: PersonalStore { session.personal }
  private var thread: PersonalThread { store.thread }
  private var notice: Notice { page.actions.notice }
  private var draft: Draft { navigator.personalDraft }

  private var look: Look {
    if store.problem == .tooOld { return .tooOld }
    guard let state = store.state else {
      return if case .failed(let text) = store.problem { .failed(text) } else { .loading }
    }
    if let problem = state.problem { return .broken(problem) }
    if !state.isSetUp { return .start }
    return state.isOn ? .thread : .off
  }

  /// Nothing covers the thread.
  private var isOnTop: Bool {
    sheet == nil && navigator.covers == 0 && !navigator.isSidebarOpen && !navigator.isPairing && !navigator.isSettingsOpen
  }
  /// The live part. A computer that sends its stream counts the messages as shown here, and under Today they are not.
  private var followed: String? { if case .today = sheet { nil } else { thread.live?.id } }
  /// See ``Navigator/seesPersonal``.
  private var seesEnd: Bool { look == .thread && isOnTop && isAtEnd }

  var body: some View {
    let look = look
    content(look)
      .background(Theme.background)
      .measuresCards(into: $room)
      .safeAreaInset(edge: .top, spacing: 0) {
        // A short gap of the link shows nothing, like the banner above.
        PersonalStatusLine(actions: page.actions, isOnline: session.link.isOnline || !session.tellsLinkIsDown)
      }
      .linkBanner(session)
      .navigationTitle(PersonalWords.name(store.state))
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        if look == .thread {
          ToolbarItem(placement: .topBarTrailing) { today.id(width) }
          ToolbarItem(placement: .topBarTrailing) { menu }
        } else {
          ToolbarItem(placement: .topBarTrailing) { HostMenu(session: session) }
        }
      }
      .motion(Motion.smooth, value: look)
      .sheet(item: $sheet) { show($0) }
      .confirmationDialog("Turn Personal off?", isPresented: $isTurningOff, titleVisibility: .visible) {
        Button("Turn off", role: .destructive) { turnOff() }
        Button("Keep it on", role: .cancel) {}
      } message: {
        Text(OffWords.text(store.jobs, host: session.host.name))
      }
      .task { await store.use(.thread) }
      .task { await store.use(.messages) }
      .task { await store.use(.jobs) }
      .task { await store.use(.changes) }
      .task(id: followed) { if followed != nil { await thread.live?.follow() } }
      // The computer sends no notification while this phone reads the stream, so the hand feels a new message.
      .sensoryFeedback(.warning, trigger: store.state?.unread) { old, new in
        guard let old, let new else { return false }
        return !Set(new).isSubset(of: old)
      }
      .onChange(of: News(isLoaded: thread.isLoaded, at: store.stateAt), initial: true) {
        if thread.isLoaded, let state = store.state { thread.open(unread: state.unread) }
      }
      .onChange(of: navigator.opened) { _, opened in if opened != nil { sheet = nil } }
      .onChange(of: look, initial: true) {
        // Without a thread there is no card to go to.
        switch look {
        case .tooOld, .broken, .start, .off: navigator.opened = nil
        case .loading, .failed, .thread: break
        }
      }
      .onChange(of: seesEnd) { navigator.seesPersonal = seesEnd }
      .onChange(of: phase) { if phase == .background { thread.leave() } }
      .onAppear(perform: connect)
      .onDisappear {
        (navigator.seesPersonal, navigator.opened) = (false, nil)
        thread.leave()
        page.disconnect()
      }
  }

  /// The line above the first new card is set once for each visit, from the first state that the computer sent.
  private struct News: Equatable {
    var isLoaded: Bool
    var at: Date?
  }

  private func connect() {
    navigator.seesPersonal = seesEnd
    page.openTool = { sheet = .tool(session: $0, $1) }
    page.selectText = { sheet = .text($0) }
    page.endTurn = { endTurn($0) }
    page.actions.ask = { ask($0) }
    page.actions.edit = { sheet = .edit(.job($0)) }
    page.actions.openMessage = { sheet = .today([.message($0)]) }
    page.actions.openJob = { sheet = .today([.job($0)]) }
    #if DEBUG
      openDemo()
    #endif
  }

  // MARK: Content

  @ViewBuilder private func content(_ look: Look) -> some View {
    switch look {
    case .loading: placeholder
    case .tooOld:
      PersonalMessagePage(
        icon: "arrow.down.circle", title: "Update Portato on \(session.host.name)",
        text: "The version on that computer does not have Personal yet."
      ) { Button("Try again") { store.ask() }.buttonStyle(.portato(.secondary, wide: false)) }
    case .failed(let text):
      PersonalMessagePage(icon: "exclamationmark.triangle", title: "Personal did not load", text: text) {
        Button("Try again") { store.ask() }.buttonStyle(.portato(.secondary, wide: false))
      }
    case .broken(let problem): broken(problem)
    case .start: PersonalStartView(session: session)
    case .off: PersonalOffView(session: session) { sheet = .file($0) }
    case .thread: conversation
    }
  }

  private func broken(_ problem: PersonalState.Problem) -> some View {
    let host = session.host.name
    let text =
      switch problem {
      case .locked: "Another copy of Portato on \(host) uses it now. Quit that copy."
      case .unreadable: "Its records on \(host) cannot be read. Open Personal there."
      case .newer: "A newer Portato wrote its records. Update Portato on \(host)."
      }
    return PersonalMessagePage(icon: "exclamationmark.triangle", title: "Personal cannot start", text: text) {}
  }

  @ViewBuilder private var conversation: some View {
    if thread.isLoaded || !thread.isEmpty || !store.rows().isEmpty || (!session.link.isOnline && store.messages != nil) {
      PersonalThreadView(page: page, draft: draft, isOnTop: isOnTop, isAtEnd: $isAtEnd) { notSet in
        sheet = .edit(.reminder(notSet.text, at: notSet.at))
      }
      .safeAreaInset(edge: .bottom, spacing: 0) {
        if let live = thread.live {
          AskStack(session: session, store: live, room: room.most(isLarge: type.isAccessibilitySize))
            .padding(.horizontal, 12)
            .readableWidth()
        }
      }
      .safeAreaBar(edge: .bottom, spacing: 0) { PersonalBar(actions: page.actions, draft: draft) }
    } else if let failure = store.failures[.thread] {
      PersonalMessagePage(icon: "exclamationmark.triangle", title: "The conversation did not load", text: failure) {
        Button("Try again") { store.reload(.thread) }.buttonStyle(.portato(.secondary, wide: false))
      }
    } else {
      placeholder
    }
  }

  private var placeholder: some View {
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
    .accessibilityLabel("Loading Personal")
  }

  // MARK: Bar

  private var today: some View {
    Button {
      sheet = .today([])
    } label: {
      Image(systemName: "checklist")
        .overlay(alignment: .topTrailing) {
          if store.needs > 0 { CountBadge(count: store.needs).offset(x: 9, y: -8) }
        }
    }
    .accessibilityLabel("Today")
    .accessibilityValue(store.needs > 0 ? "\(store.needs) \(store.needs == 1 ? "needs" : "need") you" : "")
  }

  private var menu: some View {
    Menu("More", systemImage: "ellipsis") {
      Section {
        PauseMenu(actions: page.actions) { isPaused in
          Label(isPaused ? "Resume" : "Pause", systemImage: isPaused ? "play" : "pause")
          Text("Reminders still come")
        }
      }
      Section {
        Button("Export", systemImage: "square.and.arrow.up") { export() }
        Button("Turn off", systemImage: "power", role: .destructive) { isTurningOff = true }
      }
      .disabled(!session.link.isOnline)
    }
  }

  @ViewBuilder private func show(_ sheet: Sheet) -> some View {
    switch sheet {
    case .tool(let id, let index):
      if let part = thread.store(of: id) { ToolSheet(context: page.context(part), index: index, folder: nil) }
    case .text(let text): SelectTextSheet(text: text)
    case .today(let path): TodaySheet(session: session, path: path) { ask($0) }
    case .edit(let subject):
      PlanEditor(session: session, subject: subject) {
        if case .reminder(_, let at) = subject {
          store.settle(at)
          notice.say("The reminder is set.", .success)
        }
      }
    case .file(let url): ShareSheet(file: url)
    }
  }

  // MARK: Actions

  private func ask(_ subject: PersonalSubject) {
    let isCovered = sheet != nil
    sheet = nil
    store.subject = subject
    Task {
      // The keyboard does not come while a sheet goes.
      if isCovered { try? await Task.sleep(for: .milliseconds(600)) }
      draft.focus()
    }
  }

  private func turnOff() {
    Task {
      await notice.run("Personal is still on.") { [store] () throws(RemoteError) in try await store.turn(on: false) }
    }
  }

  private func export() {
    Task {
      await notice.run("The export did not work.") { [store] () throws(RemoteError) in
        let url = try await ExportFile.make(store)
        sheet = .file(url)
      }
    }
  }

  private func endTurn(_ action: Outcome.Action) {
    let text: String
    switch action {
    case .pickModel: return
    case .goOn: text = "continue"
    case .sendAgain:
      guard case .user(let last) = thread.live?.state.entries.last(where: \.startsTurn)?.body else { return }
      text = last.text
    }
    Task { await notice.run { [store] () throws(RemoteError) in try await store.send(again: text) } }
  }

  #if DEBUG
    private func openDemo() {
      switch Demo.screen {
      case "personal-today": sheet = .today([])
      case "personal-messages": sheet = .today([.messages])
      case "personal-jobs": sheet = .today([.jobs])
      case "personal-job": sheet = .today([.jobs, .job("j_gpu")])
      case "personal-memory": sheet = .today([.memory])
      case "personal-editor": sheet = .edit(.reminder("Water the plants", at: .now))
      default: break
      }
    }
  #endif
}

/// Pause, or Resume while it is paused. The caller draws the button.
struct PauseMenu<Name: View>: View {
  let actions: PersonalActions
  @ViewBuilder let label: (_ isPaused: Bool) -> Name

  var body: some View {
    let isPaused = actions.store.state?.isPaused == true
    Group {
      if isPaused {
        Button {
          run("It is still paused.") { [store = actions.store] () throws(RemoteError) in try await store.resume() }
        } label: {
          label(true)
        }
      } else {
        Menu {
          Button("For an hour") { pause(.hour) }
          Button("Until tomorrow") { pause(.tomorrow) }
          Button("Until I resume it") { pause(nil) }
        } label: {
          label(false)
        }
      }
    }
    .disabled(!actions.session.link.isOnline)
  }

  private func pause(_ until: When?) {
    run("It is not paused.") { [store = actions.store] () throws(RemoteError) in try await store.pause(until: until) }
  }

  private func run(_ failure: String, _ action: @escaping () async throws(RemoteError) -> Void) {
    Task { await actions.notice.run(failure, action) }
  }
}

/// A page that says one thing, for example that the computer needs an update.
struct PersonalMessagePage<Buttons: View>: View {
  let icon: String
  let title: String
  let text: String
  @ViewBuilder let buttons: Buttons

  var body: some View {
    ScrollView {
      VStack(spacing: 16) {
        IconTile(systemImage: icon)
        VStack(spacing: 6) {
          Text(title).font(.display(.title3)).displayTracking(19).accessibilityAddTraits(.isHeader)
          Text(text).font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
        }
        buttons
      }
      .multilineTextAlignment(.center)
      .frame(maxWidth: 380)
      .frame(maxWidth: .infinity)
      .padding(.horizontal, 16)
      .padding(.vertical, 12)
    }
    .defaultScrollAnchor(.center, for: .alignment)
  }
}

/// The export of the notes and jobs as a file for the share sheet.
enum ExportFile {
  static func make(_ store: PersonalStore) async throws(RemoteError) -> URL {
    let answer = try await store.export()
    PersonalExport.remove()
    let folder = PersonalExport.folder, name = PlainText.oneLine(answer.name).replacing("/", with: "-")
    let file = folder.appending(path: name.isEmpty || name.hasPrefix(".") ? "Personal.md" : name)
    do {
      try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
      try Data(answer.text.utf8).write(to: file, options: .completeFileProtection)
    } catch {
      throw .refused(message: "This \(UIDevice.current.model) could not write the file.", code: "", reason: nil, status: 0)
    }
    return file
  }
}
