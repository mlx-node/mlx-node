import Foundation
import Observation

public struct NewConversation: Sendable {
  public enum Place: Sendable, Equatable {
    case chat
    case folder(String)
    /// Work without a folder: the host makes one for the conversation.
    case noFolder
  }
  public var place: Place
  public var text: String
  /// Only a model that the person picked. Nil: the computer takes its own at that moment.
  public var modelId: String?
  public var thinking: ThinkingLevel?
  public var plan: Bool
  /// Work: the mode that the person saw at Send. The conversation never starts above it.
  public var permissionMode: PermissionMode
  /// The temp folder that the confirm for Auto named.
  public var temp: String?
  public var attachments: [Attachment]

  public init(
    place: Place, text: String, modelId: String? = nil, thinking: ThinkingLevel? = nil, plan: Bool = false,
    permissionMode: PermissionMode = .ask, temp: String? = nil, attachments: [Attachment] = []
  ) {
    self.place = place
    self.text = text
    self.modelId = modelId
    self.thinking = thinking
    self.plan = plan
    self.permissionMode = permissionMode
    self.temp = temp
    self.attachments = attachments
  }
}

/// One open host: its link, its lists and its engine.
@MainActor @Observable
public final class HostSession: Identifiable {
  public nonisolated let id: String
  /// The session has no computer: ``DemoChannel`` answers.
  public nonisolated let isDemo: Bool
  /// The vault's entry: the host can change its name and its addresses while the link is open.
  public var host: SavedHost { vault?.hosts.first { $0.id == id } ?? paired }
  public private(set) var link: LinkState = .connecting
  /// Why the link was down before this try.
  public private(set) var linkProblem: LinkProblem?
  private var isLinkLate = false
  /// Whether the page says that the link is down: after ``lateAfter`` without a link, or at once for a problem that
  /// does not pass. The time in the background does not count, so a return to the app shows nothing.
  public var tellsLinkIsDown: Bool { !link.isOnline && (isLinkLate || linkProblem?.canPass == false) }
  nonisolated static let lateAfter = Duration.seconds(5)
  /// Nil until the first state comes; kept while the link is down.
  public private(set) var state: HostState?
  /// When the host last told its state, also when it was the same one.
  public private(set) var stateAt = Date.distantPast
  public private(set) var engine: EngineLive?
  public private(set) var engineHistory = EngineHistory()
  public private(set) var listError: RemoteError?
  /// The providers whose new key the host checks now. After a lost answer one stays until the host has surely ended,
  /// so that no page sends the key again (Brave bills each check) or shows the list from before it.
  public private(set) var keyChecks: Set<String> = []
  /// The longest a key save takes on the host: the provider's check (10 s) and the Keychain write (8 s).
  nonisolated static let keySaveBound = Duration.seconds(20)
  public let images: ImagesStore
  public let uploads: Uploads
  public let personal: PersonalStore

  private var lists: [ChatMode: [Conversation]] = [:]
  /// The last opened one is at the end.
  @ObservationIgnored private var threads: [ThreadStore] = []
  /// How many conversations keep their transcript and pictures, with the open one. An older one loads again.
  static let keptThreads = 5
  @ObservationIgnored private let paired: SavedHost
  @ObservationIgnored private let vault: HostVault?
  @ObservationIgnored private let channel: any HostChannel
  @ObservationIgnored private let clock: any Clock<Duration>
  @ObservationIgnored private var tasks: [Task<Void, Never>] = []
  @ObservationIgnored private var lateness: Task<Void, Never>?
  @ObservationIgnored private var isPaused = false

  public init(
    host: SavedHost, channel: any HostChannel, vault: HostVault? = nil, images: ImagesStore = ImagesStore(),
    uploads: Uploads = Uploads(), personal: PersonalStore = PersonalStore(), isDemo: Bool = false,
    clock: any Clock<Duration> = ContinuousClock()
  ) {
    id = host.id
    self.images = images
    self.uploads = uploads
    self.personal = personal
    self.isDemo = isDemo
    paired = host
    self.vault = vault
    self.channel = channel
    self.clock = clock
    images.connect(channel)
    uploads.connect(channel, computer: host.name)
    personal.connect(channel, host: host.id)
  }

  /// Whether this session was opened with the pairing of `host`. A new pairing has a new token.
  func isPaired(as host: SavedHost) -> Bool {
    paired.id == host.id && paired.pairedAt == host.pairedAt && paired.fingerprint == host.fingerprint
  }

  // MARK: Life

  public func start() {
    guard tasks.isEmpty else { return }
    tasks.append(
      Task { [weak self, channel] in
        for await state in await channel.states() {
          guard let self else { return }
          let wasOnline = self.link.isOnline
          self.follow(state)
          guard state.isOnline, !wasOnline else { continue }
          for thread in self.threads { Task { await thread.releaseEdits() } }
          self.images.refresh()
          self.personal.linked()
          await self.refreshLists()
        }
      })
    tasks.append(
      Task { [weak self, channel] in
        for await event in await channel.stream(.host) { await self?.receive(host: event) }
      })
    Task { [channel] in await channel.start() }
  }

  private func follow(_ state: LinkState) {
    link = state
    if state.isOnline { return forgetGap() }
    guard !isPaused else { return }
    if case .offline(let problem, _) = state { linkProblem = problem }
    countGap()
  }

  private func countGap() {
    guard lateness == nil else { return }
    lateness = Task { [weak self, clock] in
      try? await clock.sleep(for: Self.lateAfter)
      if !Task.isCancelled { self?.isLinkLate = true }
    }
  }

  private func forgetGap() {
    lateness?.cancel()
    (lateness, isLinkLate, linkProblem) = (nil, false, nil)
  }

  public func pause() async {
    isPaused = true
    forgetGap()
    await channel.pause()
  }
  public func resume() async {
    isPaused = false
    if !link.isOnline { countGap() }
    await channel.start()
    await channel.wake()
  }
  public func retry() async { await channel.wake() }

  public func stop() async {
    tasks.forEach { $0.cancel() }
    tasks = []
    lateness?.cancel()
    await channel.stop()
  }

  private func receive(host event: JSON) async {
    switch event.type.string {
    case "state":
      let next = HostState(event.state), engine = state?.inference
      if next != state { state = next }
      stateAt = .now
      if let engine, engine != next.inference { images.refresh() }
    case "personal": personal.take(event.state)
    case "conversations-changed": await refreshLists()
    default: break
    }
  }

  // MARK: Conversations

  /// Newest first; nil until the first answer.
  public func conversations(_ mode: ChatMode) -> [Conversation]? {
    guard let list = lists[mode] else { return nil }
    let known = Set(list.map(\.id))
    let fresh = (state?.unlisted ?? []).filter { $0.mode == mode && !known.contains($0.id) }
    return (fresh + list).sorted { $0.updatedAt > $1.updatedAt }
  }

  public func waitingCount(_ mode: ChatMode) -> Int { state?.waitingCount(mode) ?? 0 }

  public func refreshLists() async {
    for mode in ChatMode.listed {
      do {
        let body = try await channel.call("GET", "/api/chat/conversations?mode=\(mode.rawValue)", nil)
        lists[mode] = body.conversations.array.compactMap(Conversation.init)
        listError = nil
      } catch {
        listError = error
      }
    }
  }

  public func thread(_ id: String) -> ThreadStore {
    if let last = threads.last, last.id == id { return last }
    let thread = threads.first { $0.id == id } ?? ThreadStore(id: id, channel: channel)
    let others = threads.filter { $0.id != id }
    let old = others.dropLast(Self.keptThreads - 1).filter(\.isInUse)
    threads = old + others.suffix(Self.keptThreads - 1) + [thread]
    return thread
  }

  public func create(_ new: NewConversation) async throws(RemoteError) -> Conversation {
    var body: [String: JSON] = [:]
    switch new.place {
    case .chat: break
    case .folder(let path): body["cwd"] = .string(path)
    case .noFolder: body["noFolder"] = true
    }
    if new.place != .chat {
      let draft = UUID().uuidString.lowercased()
      try await pickMode(new.permissionMode, draft: draft, place: body, temp: new.temp)
      body["draft"] = .string(draft)
      body["shownMode"] = .string(new.permissionMode.rawValue)
    }
    body["mode"] = new.place == .chat ? "chat" : "work"
    body["text"] = .string(new.text)
    if let model = new.modelId { body["modelId"] = .string(model) }
    if let thinking = new.thinking { body["thinking"] = .string(thinking.rawValue) }
    if new.plan, new.place != .chat { body["plan"] = true }
    if !new.attachments.isEmpty { body["attachments"] = .array(new.attachments.map(\.json)) }
    let answer = try await channel.call("POST", "/api/chat/conversations", .object(body))
    guard let conversation = Conversation(answer.conversation) else { throw .unknownOutcome }
    thread(conversation.id).remember(
      ThreadStore.Sent(text: new.text, attachments: new.attachments, plan: new.place == .chat ? nil : new.plan))
    return conversation
  }

  /// The host starts a draft without a pick in the default of its Settings.
  private func pickMode(
    _ mode: PermissionMode, draft: String, place: [String: JSON], temp: String?
  ) async throws(RemoteError) {
    let start = state?.permissionDefault ?? .ask
    guard mode != start else { return }
    let isUp = mode > start
    var body: [String: JSON] = isUp ? place : [:]
    body["mode"] = .string(mode.rawValue)
    body["up"] = .bool(isUp)
    if isUp, mode == .auto, let temp { body["temp"] = .string(temp) }
    _ = try await channel.call("POST", "/api/chat/drafts/\(draft)/permission-mode", .object(body))
  }

  /// Whether the person has hooks on the host that can ask before a tool runs in `folder`; nil for no folder. True
  /// when the host does not say.
  public func hasToolHooks(in folder: String?) async -> Bool {
    var components = URLComponents()
    components.path = "/api/chat/work/hooks"
    components.queryItems = [folder.map { URLQueryItem(name: "cwd", value: $0) } ?? .init(name: "noFolder", value: "1")]
    return (try? await channel.call("GET", components.portatoPath, nil))?.userHooks.bool ?? true
  }

  public func rename(_ id: String, to title: String) async throws(RemoteError) {
    _ = try await channel.call("PATCH", "/api/chat/conversations/\(id)", ["title": .string(title)])
    await refreshLists()
  }

  public func delete(_ id: String) async throws(RemoteError) {
    _ = try await channel.call("DELETE", "/api/chat/conversations/\(id)", nil)
    threads.removeAll { $0.id == id }
    for mode in ChatMode.listed { lists[mode]?.removeAll { $0.id == id } }
  }

  /// The folders inside `path` on the host; nil for the home folder.
  public func folders(in path: String?) async throws(RemoteError) -> FolderListing {
    var components = URLComponents()
    components.path = "/api/remote/fs"
    if let path { components.queryItems = [URLQueryItem(name: "path", value: path)] }
    return FolderListing(try await channel.call("GET", components.portatoPath, nil))
  }

  // MARK: Work folder

  public func git(in folder: String) async throws(RemoteError) -> WorkGit {
    WorkGit(try await channel.call("GET", path("/api/chat/work/git", "cwd", folder), nil))
  }

  public func switchBranch(_ branch: String, in folder: String) async throws(RemoteError) -> WorkSwitch {
    let body: JSON = ["cwd": .string(folder), "branch": .string(branch)]
    return WorkSwitch(try await channel.call("POST", "/api/chat/work/git/switch", body))
  }

  /// Whether a message can attach the folder.
  public func checkFolder(_ folder: String) async throws(RemoteError) -> FolderCheck {
    FolderCheck(try await channel.call("GET", path("/api/chat/work/attach-folder", "path", folder), nil))
  }

  private func path(_ route: String, _ name: String, _ value: String) -> String {
    var components = URLComponents()
    components.path = route
    components.queryItems = [URLQueryItem(name: name, value: value)]
    return components.portatoPath
  }

  // MARK: Answers

  /// The most tokens one reply may use in Chat and Work, thinking not counted. Nil for a host without the setting.
  public func maxOutputTokens() async throws(RemoteError) -> Int? {
    try await channel.call("GET", "/api/chat/work/settings", nil).maxAnswerTokens.int
  }

  public func setMaxOutputTokens(_ tokens: Int) async throws(RemoteError) -> Int? {
    let body: JSON = ["maxAnswerTokens": .number(Double(tokens))]
    return try await channel.call("PUT", "/api/chat/work/settings", body).maxAnswerTokens.int
  }

  // MARK: Web search and Gmail

  public func webProviders() async throws(RemoteError) -> WebProviders {
    WebProviders(try await channel.call("GET", "/api/providers", nil))
  }

  /// Nil turns web search off. The choice is for Chat and Work.
  public func setSearch(_ provider: String?) async throws(RemoteError) -> WebProviders {
    let body: JSON = ["search": provider.map(JSON.string) ?? .null]
    return WebProviders(try await channel.call("PUT", "/api/providers/selection", body))
  }

  public func setFirecrawl(_ isOn: Bool) async throws(RemoteError) -> WebProviders {
    WebProviders(try await channel.call("PUT", "/api/providers/selection", ["firecrawl": .bool(isOn)]))
  }

  /// The host checks the key with the provider before it keeps it. A key linked from 1Password is refused.
  /// `picks`: a saved search key also becomes the search provider, in the same check, so no choice comes between.
  public func saveKey(
    _ key: String, for provider: WebProviders.Provider, picks: Bool = false
  ) async throws(RemoteError) -> KeySave {
    let id = provider.id
    keyChecks.insert(id)
    do throws(RemoteError) {
      var save = KeySave(try await channel.call("PUT", "/api/providers/\(id)/key", ["key": .string(key)]))
      // The host picks a provider for a new key only when search was off. A failed pick does not hide the saved key:
      // a second Save would check it again. The page loads the list when the check ends.
      if save.isSaved, picks, provider.isSearch, save.providers.picked != id, let picked = try? await setSearch(id) {
        save.providers = picked
      }
      keyChecks.remove(id)
      return save
    } catch {
      if error == .unknownOutcome {
        Task { [weak self, clock] in
          try? await clock.sleep(for: Self.keySaveBound)
          self?.keyChecks.remove(id)
        }
      } else {
        keyChecks.remove(id)
      }
      throw error
    }
  }

  /// Turns Gmail on or off in one mode, for every account.
  public func setGmail(_ isOn: Bool, in mode: ChatMode) async throws(RemoteError) {
    let field: String
    switch mode {
    case .chat: field = "useInChat"
    case .work: field = "useInWork"
    case .personal: return
    }
    _ = try await channel.call("PUT", "/api/gmail/switches", .object([field: .bool(isOn)]))
  }

  // MARK: Engine

  /// Reads the engine until the calling task ends.
  public func watchEngine() async {
    for await event in await channel.stream(.live) where event.type.string == "runtime" {
      let next = EngineLive(event.snapshot)
      engine = next
      engineHistory.add(next)
    }
  }

  public func startEngine() async throws(RemoteError) { _ = try await channel.call("POST", "/api/engine/start", nil) }
  public func stopEngine() async throws(RemoteError) { _ = try await channel.call("POST", "/api/engine/stop", nil) }
}

extension URLComponents {
  /// The path with its query. A `+` is written as `%2B`, because the host reads a plain one as a space.
  var portatoPath: String {
    guard let query = percentEncodedQuery else { return percentEncodedPath }
    return percentEncodedPath + "?" + query.replacing("+", with: "%2B")
  }
}
