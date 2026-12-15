import Foundation
import Observation

/// One conversation: its live state and the actions on it.
@MainActor @Observable
public final class ThreadStore: Identifiable {
  public let id: String
  public private(set) var state = ThreadState()

  @ObservationIgnored private let channel: any HostChannel
  @ObservationIgnored private var pictures: [String: Data] = [:]
  private var base: String { "/api/chat/conversations/\(id)" }

  init(id: String, channel: any HostChannel) {
    self.id = id
    self.channel = channel
  }

  /// Follows the conversation until the calling task ends.
  public func follow() async {
    while !Task.isCancelled, state.gone == nil {
      for await event in await channel.stream(.conversation(id)) {
        guard let next = await Self.reduce(state, event) else { break }
        state = next
        if next.gone != nil { return }
      }
      if Task.isCancelled { return }
      await Task.yield()
    }
  }

  @concurrent
  private static func reduce(_ state: ThreadState, _ event: JSON) async -> ThreadState? {
    var next = state
    return next.apply(event) ? next : nil
  }

  public enum WhenBusy: String, Sendable { case queue, now }

  /// `whenBusy` is for a conversation that answers now: the message waits its turn, or it goes into the answer (Work).
  public func send(_ text: String, images: [PreparedImage] = [], whenBusy: WhenBusy? = nil, plan: Bool? = nil)
    async throws(RemoteError)
  {
    var body: [String: JSON] = ["text": .string(text)]
    if let whenBusy { body["whenBusy"] = .string(whenBusy.rawValue) }
    if let plan { body["plan"] = .bool(plan) }
    if !images.isEmpty { body["attachments"] = .array(images.map(\.json)) }
    _ = try await channel.call("POST", base + "/prompt", .object(body))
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

  public func removeQueued(_ rowId: String) async throws(RemoteError) {
    _ = try await channel.call("DELETE", base + "/queue/\(rowId)", nil)
  }

  /// Lets a held queue go on.
  public func releaseQueue() async throws(RemoteError) {
    _ = try await channel.call("POST", base + "/queue/release", nil)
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
