import PortatoKit
import SwiftUI

/// An empty page with the composer. The first message makes the conversation and takes this page's place.
struct NewConversationView: View {
  let session: HostSession
  let mode: ChatMode
  @Environment(Navigator.self) private var navigator
  @State private var page = UUID()
  @State private var place: WorkPlace
  @State private var modelId: String?
  @State private var thinking: ThinkingLevel?
  @State private var problem: String?
  /// The picked permission mode; nil for the host's default. It counts for the folder that its confirm named.
  @State private var permission: PermissionMode?
  @State private var confirmedTemp: String?
  @State private var hasHooks: Bool?
  @State private var isModelOpen = false
  @State private var pick = ModelPick()
  @State private var isModeOpen = false
  @State private var isBrowsing = false
  @State private var git: WorkGit?
  /// The folder that ``git`` is of.
  @State private var gitFolder: String?
  @State private var failures = 0

  init(session: HostSession, mode: ChatMode) {
    self.session = session
    self.mode = mode
    _place = State(initialValue: WorkPlace.last(on: session.host.id))
  }

  private var draft: Draft { navigator.draft(mode == .chat ? "new-chat" : "new-work") }
  private var host: HostState? { session.state }
  private var pickedId: String? { modelId ?? host?.defaultModelId }
  private var model: ChatModel? { host?.model(pickedId) }

  private var startMode: PermissionMode { host?.permissionDefault ?? .ask }
  private var shownMode: PermissionMode { permission ?? startMode }
  private var temp: String? { host?.tempFolder(for: place.path) }
  private var folderName: String? { place.path.map { ($0 as NSString).lastPathComponent } }

  private var recent: [String] {
    var paths: [String] = []
    for item in session.conversations(.work) ?? [] where !item.noFolder && item.cwdProblem == nil {
      if let cwd = item.cwd, !paths.contains(cwd) { paths.append(cwd) }
    }
    return Array(paths.prefix(5))
  }

  private var blocked: String? {
    if !session.link.isOnline { return "\(session.host.name) is not connected." }
    if host?.inference == .stopped || host?.models.isEmpty == true { return "No model can answer now." }
    if mode == .work, place == .none { return "Choose a folder first." }
    return nil
  }

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 20) {
        EngineOffCard(session: session)
        if mode == .chat { chatHeading } else { workHeading }
      }
      .padding(.horizontal, 20)
      .padding(.vertical, 24)
      .readableWidth()
    }
    .defaultScrollAnchor(mode == .chat ? .center : .top, for: .alignment)
    .scrollDismissesKeyboard(.interactively)
    .background(Theme.background)
    .safeAreaBar(edge: .bottom, spacing: 0) { bar }
    .linkBanner(session)
    .navigationTitle(mode == .chat ? "New chat" : "New work")
    .navigationBarTitleDisplayMode(.inline)
    .toolbarVisibility(.hidden, for: .tabBar)
    .modelSheet(
      isPresented: $isModelOpen,
      ModelSheet(
        pick: pick, state: host, modelId: pickedId, thinking: thinking,
        pickModel: {
          modelId = $0
          return nil
        },
        pickThinking: {
          thinking = $0
          return nil
        })
    )
    .sheet(isPresented: $isBrowsing) {
      FolderBrowser(session: session, start: place.path) { choose(.folder($0)) }
    }
    .sheet(isPresented: $isModeOpen) {
      PermissionSheet(
        current: shownMode, folderName: folderName, hostName: session.host.name, temp: temp, startMode: startMode,
        hasHooks: hasHooks, isNew: true
      ) {
        permission = $0
        confirmedTemp = temp
        return nil
      }
      .task {
        hasHooks = nil
        hasHooks = await session.hasToolHooks(in: place.path)
      }
    }
    .sensoryFeedback(.error, trigger: failures)
    .onAppear { navigator.newPage[mode] = page }
    .motion(Motion.smooth, value: git)
    .task(id: GitPlace(path: place.path, isOnline: session.link.isOnline)) {
      // A new connection keeps the branch on screen, so that Send can see a change.
      if gitFolder != place.path { (git, gitFolder) = (nil, place.path) }
      guard mode == .work, let path = place.path, session.link.isOnline else { return }
      if let read = try? await session.git(in: path), !Task.isCancelled { git = read }
    }
    #if DEBUG
      .onAppear { isBrowsing = Demo.screen == "folder-browser" }
    #endif
  }

  private struct GitPlace: Equatable {
    var path: String?
    var isOnline: Bool
  }

  private var chatHeading: some View {
    VStack(spacing: 14) {
      Image("Mascot").resizable().scaledToFit().frame(width: 64, height: 64)
        .clipShape(.rect(cornerRadius: 15, style: .continuous))
        .accessibilityHidden(true)
      Text("What do you want to know?").font(.display(.title3)).multilineTextAlignment(.center)
    }
    .frame(maxWidth: .infinity)
  }

  private var workHeading: some View {
    VStack(alignment: .leading, spacing: 12) {
      PlaceCard(
        place: place, recent: recent, scratchRoot: host?.scratchRoot ?? "~/Portato", choose: choose,
        browse: { isBrowsing = true }
      ) {
        if let path = place.path, case .repo(let repo) = git {
          Divider().overlay(Theme.border)
          BranchRow(session: session, folder: path, repo: repo) { if place.path == path { git = $0 } }
            .transition(.opacity)
        }
      }
      Text(
        "The agent reads files, edits them and runs commands on \(session.host.name). \(startNote)"
      )
      .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
    }
  }

  private var startNote: String {
    if shownMode == .ask { return "It asks before each command and each edit; reading files does not ask." }
    let note = shownMode.note(folder: folderName.map(PlainText.oneLine) ?? "the work folder", temp: temp)
    return "It starts in \(shownMode.name). \(note)"
  }

  private func choose(_ place: WorkPlace) {
    if place != self.place { permission = nil }
    self.place = place
    place.save(on: session.host.id)
  }

  private var bar: some View {
    VStack(spacing: 8) {
      if let problem { ProblemLine(text: problem).padding(.horizontal, 12) }
      Composer(
        session: session, placeholder: mode == .chat ? "Message" : "Give the agent a task", mode: mode, draft: draft,
        takesImages: model?.takesImages ?? false, isPlanning: false, isBusy: false, blocked: blocked,
        appCommands: mode == .work ? [.plan] : [], send: send,
        stop: {}
      ) {
        ModelPill(
          name: pickedId == nil ? "Model" : host.modelName(pickedId), modelId: pickedId, level: model?.level(thinking)
        ) { isModelOpen = true }
        if mode == .work, place != .none {
          PillButton(text: shownMode.name, icon: shownMode.icon, tone: shownMode.tone, chevron: false) {
            isModeOpen = true
          }
          .accessibilityLabel("Permission mode: \(shownMode.name)")
        }
      }
    }
    .padding(.horizontal, 12)
    .padding(.vertical, 8)
    .readableWidth()
    .motion(Motion.smooth, value: problem)
  }

  private func send(_ kind: SendKind) async {
    let (draft, page) = (draft, page)
    var sent = draft.take()
    switch Slash.read(sent.text, mode: mode, names: nil) {
    case .text, .agent: break
    case .app(.plan, let rest):
      sent = Draft.Sent(text: rest, attachments: sent.attachments, plan: true)
      if rest.isEmpty { return draft.giveBack(sent) }
    case .app, .refused:
      draft.giveBack(sent)
      problem = "No such command here."
      failures += 1
      return
    }
    let new = NewConversation(
      place: mode == .chat ? .chat : place.path.map { .folder($0) } ?? .noFolder,
      text: sent.text, modelId: pickedId, thinking: thinking, plan: sent.plan ?? false, permissionMode: shownMode,
      temp: confirmedTemp, attachments: sent.attachments)
    problem = nil
    // The branch can change on the computer while this page is open.
    if case .repo(let shown) = git, let path = place.path, let now = try? await session.git(in: path),
      case .repo(let repo) = now, repo.head != shown.head
    {
      if place.path == path { git = now }
      draft.giveBack(sent)
      problem = "\(PlainText.oneLine(PlainText.lastPart(path))) is now on \(PlainText.oneLine(repo.head)). Send again to work there."
      failures += 1
      return
    }
    do throws(RemoteError) {
      let conversation = try await session.create(new)
      // The person can be on another page by now, also on a second one like this.
      guard navigator.path(mode).wrappedValue.last == .new(mode), navigator.newPage[mode] == page else { return }
      navigator.draft(conversation.id).giveBack(draft.take())
      navigator.open(.conversation(conversation.id), in: mode)
    } catch {
      draft.giveBack(sent)
      problem = error.message
      failures += 1
    }
  }
}

/// Where a new Work conversation works.
enum WorkPlace: Equatable {
  case none
  case folder(String)
  case noFolder

  var path: String? { if case .folder(let path) = self { path } else { nil } }

  private static func key(_ host: String) -> String { "workFolder.\(host)" }

  static func last(on host: String) -> WorkPlace {
    guard let saved = UserDefaults.standard.string(forKey: key(host)) else { return .none }
    return saved.isEmpty ? .noFolder : .folder(saved)
  }

  func save(on host: String) {
    UserDefaults.standard.set(path ?? "", forKey: Self.key(host))
  }
}

/// The reason why no model can answer, with the button that helps.
struct EngineOffCard: View {
  let session: HostSession
  @State private var problem: String?

  var body: some View {
    if let state = session.state {
      if state.agentMissing {
        card("The agent is not installed", "Open Portato on \(session.host.name) to install it.", canStart: false)
      } else if state.models.isEmpty {
        card("No models yet", "Download one on \(session.host.name) to start.", canStart: false)
      } else if state.inference == .stopped {
        card("Engine stopped", "The inference engine is not running.", canStart: true)
      }
    }
  }

  private func card(_ title: String, _ text: String, canStart: Bool) -> some View {
    VStack(alignment: .leading, spacing: 12) {
      VStack(alignment: .leading, spacing: 2) {
        Text(title).font(.ui(.body, .medium))
        Text(text).font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
      }
      if let problem { ProblemLine(text: problem) }
      if canStart {
        AsyncButton("Start engine") {
          do throws(RemoteError) {
            try await session.startEngine()
            problem = nil
          } catch {
            problem = error.message
          }
        }
        .buttonStyle(.portato())
      }
    }
    .frame(maxWidth: .infinity, alignment: .leading)
    .padding(16)
    .card()
  }
}
