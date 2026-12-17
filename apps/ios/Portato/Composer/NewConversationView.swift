import PortatoKit
import SwiftUI

/// The start page: one heading and the box. The first message makes the conversation and takes this page's place.
struct NewConversationView: View {
  let session: HostSession
  let mode: ChatMode
  @Environment(Navigator.self) private var navigator
  @Environment(Portato.self) private var portato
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
  @State private var read: (folder: String, git: WorkGit)?
  @State private var failures = 0

  private var draft: Draft { navigator.draft(mode == .chat ? "new-chat" : "new-work") }
  private var host: HostState? { session.state }
  private var place: WorkPlace { navigator.place }
  /// The git state of the picked folder. An answer about another folder can come late.
  private var git: WorkGit? { read?.folder == place.path ? read?.git : nil }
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
    return Array(paths.prefix(6))
  }

  private var blocked: String? {
    if !session.link.isOnline { return "\(session.host.name) is not connected." }
    if host?.inference == .stopped || host?.models.isEmpty == true { return "No model can answer now." }
    if mode == .work, place == .none { return "Choose a folder first." }
    return nil
  }

  var body: some View {
    ScrollView {
      VStack(spacing: 24) {
        heading
        EngineOffCard(session: session)
        NeedsYouCard(session: session)
      }
      .padding(.horizontal, 24)
      .padding(.vertical, 24)
      .readableWidth()
    }
    .defaultScrollAnchor(.center, for: .alignment)
    .scrollDismissesKeyboard(.interactively)
    .tapHidesKeyboard()
    .background(Theme.background)
    .safeAreaBar(edge: .bottom, spacing: 0) { bar }
    .linkBanner(session)
    .navigationTitle("")
    .navigationBarTitleDisplayMode(.inline)
    .toolbar { ToolbarItem(placement: .topBarTrailing) { HostMenu(session: session) } }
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
    .motion(Motion.smooth, value: place)
    // A picked mode counts for the folder that its confirm named.
    .onChange(of: place) { permission = nil }
    .onChange(of: session.conversations(.work) != nil, initial: true) {
      navigator.settlePlace(session.conversations(.work))
    }
    .task(id: GitPlace(path: place.path, isOnline: session.link.isOnline)) {
      // A new connection keeps the branch on screen, so that Send can see a change.
      guard mode == .work, let path = place.path, session.link.isOnline else { return }
      if let git = try? await session.git(in: path), !Task.isCancelled { take(git, of: path) }
    }
  }

  private func take(_ git: WorkGit, of folder: String) {
    if folder == place.path { read = (folder, git) }
  }

  private struct GitPlace: Equatable {
    var path: String?
    var isOnline: Bool
  }

  private var heading: some View {
    VStack(spacing: 8) {
      Text(title).font(.display(.title2)).displayTracking(22).accessibilityAddTraits(.isHeader)
      Text(note).foregroundStyle(Theme.secondary).fixedSize(horizontal: false, vertical: true)
    }
    .multilineTextAlignment(.center)
    .frame(maxWidth: 420)
    .contentTransition(.opacity)
  }

  private var title: String {
    guard mode == .work else { return "Ask anything" }
    switch place {
    case .none: return "Work in a folder"
    case .folder(let path): return "Work in \(PlainText.oneLine(PlainText.lastPart(path)))"
    case .noFolder: return "Work without a folder"
    }
  }

  private var note: String {
    guard mode == .work else {
      return session.isDemo ? "The answers were written in advance." : "Your own models answer on \(session.host.name)."
    }
    return switch shownMode {
    case .ask: "Commands and edits ask you first."
    case .auto: "Plain commands and edits run. The rest asks you first."
    case .bypass: "Commands and edits run without asking."
    }
  }

  private var prompt: String {
    guard mode == .work else { return "Message" }
    return place.path.map { "Describe a task for \(PlainText.oneLine(PlainText.lastPart($0)))" } ?? "Describe a task"
  }

  private var bar: some View {
    VStack(spacing: 8) {
      if let problem { ProblemLine(text: problem).padding(.horizontal, 12) }
      Composer(
        session: session, placeholder: prompt, mode: mode, draft: draft,
        takesImages: model?.takesImages ?? false, isPlanning: false, isBusy: false, blocked: blocked,
        appCommands: mode == .work ? [.plan] : [], send: send,
        stop: {}
      ) {
        ModelPill(
          name: pickedId == nil ? "Model" : host.modelName(pickedId), modelId: pickedId, level: model?.level(thinking)
        ) { isModelOpen = true }
        if mode == .work, place != .none {
          ModePill(mode: shownMode) { isModeOpen = true }
        }
      }
      .padding(.bottom, mode == .work ? 0 : 4)
      if mode == .work {
        PlaceTray(session: session, place: place, git: git, recent: recent, changed: take, choose: navigator.choose)
          .padding(.top, -6)
      }
    }
    .padding(.horizontal, 12)
    .padding(.vertical, 8)
    .readableWidth()
    .motion(Motion.smooth, value: problem)
  }

  private func send(_ kind: SendKind) async {
    let (draft, place, beginning) = (draft, place, navigator.beginnings[mode])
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
      take(now, of: path)
      draft.giveBack(sent)
      problem = "\(PlainText.oneLine(PlainText.lastPart(path))) is now on \(PlainText.oneLine(repo.head)). Send again to work there."
      failures += 1
      return
    }
    do throws(RemoteError) {
      let conversation = try await session.create(new)
      if !session.isDemo { portato.push.sentMessage() }
      // The person can have begun something else by now, and what is in the box belongs to that.
      guard navigator.page(mode) == .new, navigator.beginnings[mode] == beginning else { return }
      navigator.draft(conversation.id).giveBack(draft.take())
      navigator.open(.conversation(conversation.id), in: mode)
    } catch {
      draft.giveBack(sent)
      if navigator.beginnings[mode] == beginning {
        problem = error.message
      } else {
        let lost = place.path.map { "The message for \(PlainText.oneLine(PlainText.lastPart($0)))" } ?? "Your last message"
        problem = "\(lost) did not go out. It is in the box again. \(error.message)"
      }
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

/// The newest conversation that waits for the person, and how many more there are.
private struct NeedsYouCard: View {
  let session: HostSession
  @Environment(Navigator.self) private var navigator

  private var waiting: [Conversation] {
    ChatMode.allCases.flatMap { session.conversations($0) ?? [] }
      .filter { session.state?.active[$0.id]?.waiting == true }.sorted { $0.updatedAt > $1.updatedAt }
  }

  var body: some View {
    let waiting = waiting
    Group {
      if let first = waiting.first {
        let title = PlainText.oneLine(first.title)
        Button {
          navigator.go(to: .conversation(first.id), in: first.mode)
        } label: {
          HStack(alignment: .firstTextBaseline, spacing: 12) {
            StatusDot(color: Theme.warning)
            VStack(alignment: .leading, spacing: 2) {
              Text(title.isEmpty ? "New conversation" : title).font(.ui(.body, .medium)).lineLimit(2)
                .multilineTextAlignment(.leading)
              Text(waiting.count == 1 ? "Waits for your answer" : "Waits for your answer, and \(waiting.count - 1) more")
                .font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
            }
            Spacer(minLength: 0)
            Image(systemName: "chevron.right").font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
          }
          .padding(.horizontal, 16)
          .padding(.vertical, 12)
          .card()
          .contentShape(.rect)
        }
        .buttonStyle(.row)
        .frame(maxWidth: 420)
        .transition(.opacity)
      }
    }
    .motion(Motion.smooth, value: waiting.map(\.id))
  }
}
