import Foundation
import Observation

/// One conversation: its live state and the actions on it.
@MainActor @Observable
public final class ThreadStore: Identifiable {
  public let id: String
  /// The newest words of the row that grows are only in ``words(of:agent:)``, so that a page does not draw again for
  /// each of them.
  public private(set) var state = ThreadState()
  /// The agents whose views are open, by child session id. Their newest words are not here too.
  public private(set) var feeds: [String: AgentFeed] = [:]
  /// No event came for three seconds.
  public private(set) var isQuiet = false
  /// The views of the answers, from a host that builds them.
  public let ui = UiStore()
  /// False: the host sends no views, and a `ui` fence stays code. A button of a view speaks as the person, and in
  /// Personal only the person's own words may set or change something.
  public let hasViews: Bool
  /// By conversation or child session id.
  private var growth: [String: Growth] = [:]

  struct Growth {
    var entry: Int
    var text: String
  }

  @ObservationIgnored private let channel: any HostChannel
  /// ``state`` and ``feeds`` with every word.
  @ObservationIgnored private var newest = ThreadState()
  @ObservationIgnored private var newestFeeds: [String: AgentFeed] = [:]
  @ObservationIgnored private var lastEvent = ContinuousClock.now
  @ObservationIgnored private var silence: Task<Void, Never>?
  /// What became of the emails of this conversation, by tool call id; nil until the first answer.
  public private(set) var mail: [String: MailRecord]?
  /// The emails whose record is the one of the original of this copy.
  @ObservationIgnored private var showsMail = false
  /// Queued messages that the person edits now.
  @ObservationIgnored private var edits: Set<String> = []
  /// Queued messages whose edit ended without the host's knowledge.
  @ObservationIgnored private var openEdits: Set<String> = []
  @ObservationIgnored private var sent: [Sent] = []
  @ObservationIgnored private var pictures: [String: Data] = [:]
  @ObservationIgnored private var viewers: [String: Int] = [:]
  @ObservationIgnored private var watches: [String: Task<Void, Never>] = [:]
  /// What the newest watch of each agent calls itself to the host. The lines of an older watch do not count.
  @ObservationIgnored private var windows: [String: String] = [:]
  /// Watches whose end did not reach the host. The next `sync` ends them.
  @ObservationIgnored private var lostEnds: [(child: String, window: String)] = []
  @ObservationIgnored private var followers = 0
  /// Ends of edits that are on their way to the host.
  @ObservationIgnored private var endingEdits = 0
  /// It is on screen, or the host does not know yet that an edit ended.
  var isInUse: Bool { followers > 0 || endingEdits > 0 || !openEdits.isEmpty }
  private var base: String { "/api/chat/conversations/\(id)" }

  init(id: String, channel: any HostChannel, hasViews: Bool = true) {
    self.id = id
    self.channel = channel
    self.hasViews = hasViews
    ui.post = { [weak self] (input: UiInput) async throws(RemoteError) in try await self?.uiInput(input) }
  }

  /// The rows of a conversation that nobody follows, as its file has them now. They show until ``follow()`` has the
  /// live state.
  func show(_ stored: ThreadState) {
    if followers == 0 { state = stored }
  }

  /// Follows the conversation until the calling task ends.
  public func follow() async {
    followers += 1
    defer { followers -= 1 }
    while !Task.isCancelled, state.gone == nil {
      for await event in await channel.stream(.conversation(id, views: hasViews)) {
        guard let next = await Self.reduce(newest, event) else { break }
        newest = next
        if event.type.string == "agent-entries" || event.type.string == "ops" && event.ops.array.isEmpty {
          // Only the feed below, or only a view, changes.
        } else if let more = state.entries.growth(to: next.entries, by: event) {
          growth[id] = more
        } else {
          state = next
          growth[id] = nil
        }
        hear()
        switch event.type.string {
        case "sync":
          ui.reset(event.ui)
          for child in viewers.keys { watch(again: child) }
          let ends = lostEnds
          lostEnds = []
          for end in ends { inTurn(end.child) { await self.endWatch(end.child, end.window) } }
          if showsMail { Task { await refreshMail() } }
          // The host ends an edit when its last client leaves, so a phone that slept must ask for it again.
          for row in next.queue.items where edits.contains(row.id) && !row.isEditing {
            Task { try? await startEdit(row.id) }
          }
        case "ops", "runs": ui.apply(event.ui.array)
        case "agent-entries":
          if let child = event.childId.string, event.window.string == windows[child] {
            changeFeed(child, by: event) { $0.receive(event) }
          }
        default: break
        }
        if next.gone != nil { return }
      }
      if Task.isCancelled { return }
      await Task.yield()
    }
  }

  /// The whole text of an entry that can still grow; nil when ``state`` or ``feeds`` has it.
  public func words(of entry: Int, agent: String? = nil) -> String? {
    growth[agent ?? id].flatMap { $0.entry == entry ? $0.text : nil }
  }

  private func hear() {
    lastEvent = .now
    if isQuiet { isQuiet = false }
    guard silence == nil else { return }
    silence = Task { [weak self] in
      while let last = self?.lastEvent, case let left = .seconds(3) - last.duration(to: .now),
        left > .zero
      {
        try? await Task.sleep(for: left)
      }
      self?.silence = nil
      self?.isQuiet = true
    }
  }

  private func changeFeed(
    _ child: String, by event: JSON = .null, _ change: (inout AgentFeed) -> Void
  ) {
    guard var feed = newestFeeds[child] else { return }
    change(&feed)
    newestFeeds[child] = feed
    if let shown = feeds[child], shown.phase == feed.phase,
      let more = shown.entries.growth(to: feed.entries, by: event)
    {
      growth[child] = more
    } else {
      feeds[child] = feed
      growth[child] = nil
    }
  }

  @concurrent
  private static func reduce(_ state: ThreadState, _ event: JSON) async -> ThreadState? {
    var next = state
    return next.apply(event) ? next : nil
  }

  /// A message as this phone sent it: the transcript has neither its files nor whether it asked for a plan first.
  public struct Sent: Sendable {
    public let text: String
    public let attachments: [Attachment]
    public let plan: Bool?

    public init(text: String, attachments: [Attachment], plan: Bool?) {
      (self.text, self.attachments, self.plan) = (text, attachments, plan)
    }
  }

  func remember(_ message: Sent) { sent = sent.suffix(3) + [message] }

  /// The last message with this text; nil when another client sent it, or when the app was closed or dropped this
  /// conversation since (``HostSession/keptThreads``).
  public func sent(_ text: String) -> Sent? {
    func plain(_ text: String) -> String { text.trimmingCharacters(in: .whitespacesAndNewlines) }
    return sent.last { plain($0.text) == plain(text) }
  }

  public enum WhenBusy: String, Sendable { case queue, now }

  /// `whenBusy` is for a conversation that answers now: the message waits its turn, or it goes into the answer (Work).
  /// `uiEvent` names the view part that sent the message.
  public func send(
    _ text: String, attachments: [Attachment] = [], whenBusy: WhenBusy? = nil, plan: Bool? = nil,
    uiEvent: UiEvent? = nil
  ) async throws(RemoteError) {
    var body: [String: JSON] = ["text": .string(text)]
    if let whenBusy { body["whenBusy"] = .string(whenBusy.rawValue) }
    if let plan { body["plan"] = .bool(plan) }
    if !attachments.isEmpty { body["attachments"] = .array(attachments.map(\.json)) }
    if let uiEvent { body["uiEvent"] = uiEvent.json }
    remember(Sent(text: text, attachments: attachments, plan: plan))
    _ = try await channel.call("POST", base + "/prompt", .object(body))
  }

  /// A `Button`, an `Option` or Fix. It goes once the host has every value that this phone set in that view, with the
  /// message the host drew from them; not at all when the host refused one or the view no longer offers the press.
  public func sendUi(_ text: String, _ event: UiEvent, plan: Bool? = nil) async throws(RemoteError) {
    guard let event = await ui.settle(event) else { return }
    let text = event.kind == .send ? ui.message(event) ?? text : text
    try await send(text, whenBusy: state.isBusy ? .queue : nil, plan: plan, uiEvent: event)
  }

  /// A new value of a bound control. ``UiStore/input(_:name:value:)`` sends it.
  public func uiInput(_ input: UiInput) async throws(RemoteError) {
    _ = try await channel.call("POST", base + "/ui/input", input.json)
  }

  /// Builds the view of a `ui-request` fence again.
  public func uiPass(_ fence: UiFenceRef) async throws(RemoteError) {
    do throws(RemoteError) {
      _ = try await channel.call("POST", base + "/ui/pass", fence.json)
      ui.clearProblem(fence)
    } catch {
      ui.fail(fence, error)
      throw error
    }
  }

  public func stop() async throws(RemoteError) { _ = try await channel.call("POST", base + "/cancel", nil) }

  @discardableResult
  public func answer(_ interaction: Interaction, _ answer: InteractionAnswer) async throws(RemoteError)
    -> AnswerResult
  {
    AnswerResult(try await channel.call("POST", base + "/interactions/\(interaction.id)", answer.body))
  }

  /// `temp` is the folder that the confirm for Auto named (`HostState.tempFolder(for:)`). The host refuses a move up
  /// to Auto that does not name it.
  public func setPermissionMode(_ mode: PermissionMode, temp: String? = nil) async throws(RemoteError) {
    let isUp = mode > (state.conversation?.permissionMode ?? .ask)
    var body: [String: JSON] = ["mode": .string(mode.rawValue), "up": .bool(isUp)]
    if isUp, mode == .auto, let temp { body["temp"] = .string(temp) }
    _ = try await channel.call("POST", base + "/permission-mode", .object(body))
  }

  public func setModel(_ modelId: String) async throws(RemoteError) {
    _ = try await channel.call("PATCH", base, ["modelId": .string(modelId)])
  }

  public func setThinking(_ level: ThinkingLevel) async throws(RemoteError) {
    _ = try await channel.call("PATCH", base, ["thinking": .string(level.rawValue)])
  }

  // MARK: Queue

  public func removeQueued(_ rowId: String) async throws(RemoteError) {
    _ = try await channel.call("DELETE", base + "/queue/\(rowId)", nil)
  }

  /// Lets a held queue go on.
  public func releaseQueue() async throws(RemoteError) {
    _ = try await channel.call("POST", base + "/queue/release", nil)
  }

  public func clearQueue() async throws(RemoteError) { _ = try await channel.call("DELETE", base + "/queue", nil) }

  /// The queue sends nothing until ``endEdit(_:)`` or a new text.
  public func startEdit(_ rowId: String) async throws(RemoteError) {
    openEdits.remove(rowId)
    edits.insert(rowId)
    _ = try await channel.call("PATCH", base + "/queue/\(rowId)", ["editing": true])
  }

  /// Without a link it goes out with the next connection: another client can keep the host's hold alive until then.
  public func endEdit(_ rowId: String) async {
    endingEdits += 1
    defer { endingEdits -= 1 }
    edits.remove(rowId)
    do throws(RemoteError) {
      _ = try await channel.call("PATCH", base + "/queue/\(rowId)", ["editing": false])
    } catch {
      if case .refused = error { return }
      openEdits.insert(rowId)
    }
  }

  /// Sends the ends of edits that the host did not get.
  func releaseEdits() async {
    let rows = openEdits
    openEdits = []
    for row in rows { await endEdit(row) }
  }

  /// New text for a row. It also ends the edit.
  public func setQueued(_ rowId: String, text: String) async throws(RemoteError) {
    if let old = state.queue.items.first(where: { $0.id == rowId }).flatMap({ sent($0.text) }) {
      remember(Sent(text: text, attachments: old.attachments, plan: old.plan))
    }
    _ = try await channel.call("PATCH", base + "/queue/\(rowId)", ["text": .string(text)])
    edits.remove(rowId)
  }

  /// Work: puts a queued message into the answer that runs.
  public func sendQueuedNow(_ rowId: String) async throws(RemoteError) {
    _ = try await channel.call("POST", base + "/queue/\(rowId)/send", ["how": "now"])
  }

  // MARK: History

  /// ``ThreadState/historyEnd`` says how it ended. ``stop()`` stops it.
  public func compact() async throws(RemoteError) { _ = try await channel.call("POST", base + "/compact", nil) }

  public func recap() async throws(RemoteError) { _ = try await channel.call("POST", base + "/recap", nil) }

  public func contextUse() async throws(RemoteError) -> ContextUse {
    ContextUse(try await channel.call("GET", base + "/context", nil))
  }

  /// A copy of the conversation. With `entry` it ends with the answer to that message. The result is its id.
  public func fork(at entry: Int? = nil) async throws(RemoteError) -> String {
    let answer = try await channel.call("POST", base + "/fork", entry.flatMap(place) ?? [:])
    guard let id = answer.id.string else { throw .unknownOutcome }
    return id
  }

  /// What a rewind to the message at `entry` removes and puts back. `ts` is the time of that message: the host refuses
  /// when another message is there now.
  public func planRewind(to entry: Int, ts: Double) async throws(RemoteError) -> RewindPlan {
    let body: JSON = ["entry": .number(Double(entry)), "ts": .number(ts)]
    guard let plan = RewindPlan(try await channel.call("POST", base + "/rewind/plan", body)) else {
      throw .unknownOutcome
    }
    return plan
  }

  /// ``ThreadState/rewindEnd`` says how it ended.
  public func rewind(_ plan: RewindPlan, _ mode: RewindMode) async throws(RemoteError) {
    let body: JSON = ["token": .string(plan.token), "mode": .string(mode.rawValue)]
    _ = try await channel.call("POST", base + "/rewind", body)
  }

  private func place(_ entry: Int) -> JSON? {
    guard state.entries.indices.contains(entry) else { return nil }
    return ["entry": .number(Double(entry)), "ts": .number(state.entries[entry].ts)]
  }

  // MARK: Background work

  public enum GoalAction: String, Sendable { case pause, resume, clear }

  public func goal(_ action: GoalAction) async throws(RemoteError) {
    _ = try await channel.call("POST", base + "/goal", ["action": .string(action.rawValue)])
  }

  public func stopRun(_ runId: String) async throws(RemoteError) {
    _ = try await channel.call("POST", base + "/runs/\(runId)/stop", nil)
  }

  public func stopTask(_ taskId: String) async throws(RemoteError) {
    _ = try await channel.call("POST", base + "/tasks/\(taskId)/stop", nil)
  }

  public func stopAgent(_ childId: String) async throws(RemoteError) {
    _ = try await channel.call("POST", base + "/subagents/\(childId)/stop", nil)
  }

  public func deleteSchedule(_ scheduleId: String) async throws(RemoteError) {
    _ = try await channel.call("POST", base + "/schedules/\(scheduleId)/delete", nil)
  }

  public func message(_ childId: String, _ text: String) async throws(RemoteError) -> AgentMessageResult {
    let answer = try await channel.call("POST", base + "/subagents/\(childId)/message", ["text": .string(text)])
    return answer.result.string.flatMap(AgentMessageResult.init) ?? .error
  }

  /// Keeps ``feeds`` current for one agent until the calling task ends.
  public func watch(_ childId: String) async {
    viewers[childId, default: 0] += 1
    if newestFeeds[childId] == nil { newestFeeds[childId] = AgentFeed(childId: childId) }
    watch(again: childId)
    while !Task.isCancelled { try? await Task.sleep(for: .seconds(3600)) }
    viewers[childId, default: 1] -= 1
    guard viewers[childId] == 0 else { return }
    viewers[childId] = nil
    newestFeeds[childId] = nil
    feeds[childId] = nil
    growth[childId] = nil
    let window = windows.removeValue(forKey: childId)
    inTurn(childId) { await self.endWatch(childId, window) }
  }

  private func endWatch(_ childId: String, _ window: String?) async {
    guard let window else { return }
    do throws(RemoteError) {
      _ = try await channel.call("DELETE", "\(base)/subagents/\(childId)/watch?window=\(window)", nil)
    } catch .refused {
      return
    } catch {
      lostEnds.append((childId, window))
    }
  }

  /// The host reads a file before it holds a watch. Thus an end must not go out before the answer of the start.
  private func inTurn(_ childId: String, _ work: @escaping @MainActor () async -> Void) {
    let before = watches[childId]
    watches[childId] = Task {
      await before?.value
      await work()
    }
  }

  public func watch(again childId: String) {
    let old = windows[childId]
    let window = UUID().uuidString.lowercased()
    windows[childId] = window
    changeFeed(childId) {
      $0.phase = .loading
      $0.early = []
    }
    inTurn(childId) { [self] in
      let start: (entries: [TranscriptEntry], isLive: Bool)?
      do throws(RemoteError) {
        let path = "\(base)/subagents/\(childId)/watch"
        let answer = try await channel.call("POST", path, ["window": .string(window)])
        start = (await Self.entries(answer.entries), answer.live.bool ?? false)
      } catch {
        start = nil
      }
      if windows[childId] == window {
        changeFeed(childId) { if let start { $0.begin(start.entries, isLive: start.isLive) } else { $0.phase = .failed } }
      }
      await endWatch(childId, old)
    }
  }

  @concurrent
  private static func entries(_ json: JSON) async -> [TranscriptEntry] { json.array.map(TranscriptEntry.init) }

  // MARK: Rules

  public func neverRules() async throws(RemoteError) -> [NeverRule] {
    try await channel.call("GET", base + "/never", nil).rules.array.compactMap(NeverRule.init)
  }

  public func removeRule(_ ruleId: String) async throws(RemoteError) {
    _ = try await channel.call("DELETE", base + "/never/\(ruleId)", nil)
  }

  // MARK: Email

  private var mailBase: String { "/api/gmail/conversations/\(id)/drafts" }

  /// False when the host gave no answer: ``mail`` is then as old as before.
  @discardableResult
  public func refreshMail() async -> Bool {
    showsMail = true
    guard let answer = try? await channel.call("GET", mailBase, nil) else { return false }
    mail = (answer.drafts.object ?? [:]).compactMapValues(MailRecord.init)
    return true
  }

  /// Sends the email that `call` drafted, with the fields as the person left them.
  public func sendMail(_ call: String, _ draft: MailDraft) async throws(RemoteError) {
    let answer = try await channel.call("POST", "\(mailBase)/\(call)/send", draft.json)
    mail = (mail ?? [:]).merging([call: MailRecord(answer.draft)].compactMapValues { $0 }) { $1 }
  }

  public func discardMail(_ call: String) async throws(RemoteError) {
    let answer = try await channel.call("POST", "\(mailBase)/\(call)/discard", nil)
    mail = (mail ?? [:]).merging([call: MailRecord(answer.draft)].compactMapValues { $0 }) { $1 }
  }

  /// Opens an email again whose Send had no answer.
  public func markMailNotSent(_ call: String) async throws(RemoteError) {
    _ = try await channel.call("POST", "\(mailBase)/\(call)/not-sent", nil)
    mail?[call] = nil
  }

  // MARK: Pictures

  /// A picture that a tool call read. `session` is the agent's, when an agent made the call.
  public func picture(call: String, _ number: Int, session: String? = nil) async -> Data? {
    let key = "\(session ?? id)/\(call)/\(number)"
    if let data = pictures[key] { return data }
    let path = "/api/sessions/\(session ?? id)/pictures/\(call)/\(number)"
    for isLast in [false, true] {
      do {
        let data = try await channel.call("GET", path, nil).data.string.flatMap { Data(base64Encoded: $0) }
        pictures[key] = data
        return data
      } catch {
        // The thread asks as soon as the call ends. The agent can still have its line to write.
        guard !isLast, case .refused(_, _, _, 404) = error, (try? await Task.sleep(for: .seconds(1))) != nil
        else { return nil }
      }
    }
    return nil
  }

  /// A picture of a message, by ``UserMessage/picturesRef`` and the picture's `block`.
  public func picture(ref: String, block: Int) async -> Data? {
    let key = "\(ref).\(block)"
    if let data = pictures[key] { return data }
    var components = URLComponents()
    components.path = "/api/sessions/\(id)/prompt-pictures"
    components.queryItems = [URLQueryItem(name: "keys", value: key)]
    guard let answer = try? await channel.call("GET", components.portatoPath, nil),
      let data = answer.pictures[0].data.string.flatMap({ Data(base64Encoded: $0) })
    else { return nil }
    pictures[key] = data
    return data
  }
}
