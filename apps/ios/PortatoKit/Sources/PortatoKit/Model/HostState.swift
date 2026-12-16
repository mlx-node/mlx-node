import Foundation

public struct ChatModel: Sendable, Equatable, Identifiable {
  public var id: String
  /// Builds of one model have the same base.
  public var base: String
  public var variant: String
  public var contextTokens: Int?
  public var sizeBytes: Double?
  public var takesImages: Bool
  /// Least thinking first; empty when the model has no levels or the host does not know them yet.
  public var thinkingLevels: [ThinkingLevel]
  public var defaultThinking: ThinkingLevel?
  public var isRecommended: Bool
  /// The place of a recommended model in the host's list; the host's first choice is 0.
  public var recommendedOrder: Int?
  /// The one build of its model that fits the host best.
  public var isRecommendedBuild: Bool
  public var about: String?

  init?(_ json: JSON) {
    guard let id = json.id.string else { return nil }
    self.id = id
    base = json.base.string ?? id
    variant = json.variant.string ?? ""
    contextTokens = json.contextTokens.int
    sizeBytes = json.sizeBytes.double
    takesImages = json.images.bool ?? false
    thinkingLevels = json.thinking.levels.array.compactMap { $0.string.flatMap(ThinkingLevel.init) }
    defaultThinking = json.thinking.default.string.flatMap(ThinkingLevel.init)
    isRecommended = json.recommended.bool ?? false
    recommendedOrder = json.recommendedOrder.int
    isRecommendedBuild = json.recommendedBuild.bool ?? false
    about = json.description.string
  }
}

/// One model with its builds.
public struct ModelFamily: Sendable, Equatable, Identifiable {
  public var base: String
  /// The recommended build first, then the smallest.
  public var builds: [ChatModel]
  public var id: String { base }
  public var isRecommended: Bool { builds.contains(where: \.isRecommended) }
  public var about: String? { builds.lazy.compactMap(\.about).first }
}

/// What the host's Chat and Work can do now.
public struct HostState: Sendable, Equatable {
  public enum Inference: String, Sendable { case ready, starting, loading, stopped }
  public struct Load: Sendable, Equatable {
    public var modelId: String
    public var startedAt: Date
    /// 0 to 1 while the engine prepares its GPU kernels; nil without a count.
    public var progress: Double?
  }
  public struct Active: Sendable, Equatable {
    public var id: String
    public var mode: ChatMode
    public var busy: Bool
    public var waiting: Bool
    public var asks: Int
    /// A workflow run, a subagent, a wake or a history action runs now.
    public var background: Bool
    /// A subagent of the conversation itself runs now.
    public var helpers: Bool
  }
  public struct Request: Sendable, Equatable {
    public var session: String?
    public var phase: String?
    public var prefillDone: Int?
    public var prefillTotal: Int?
    public var generated: Int?
  }

  public var inference: Inference
  public var loading: [Load]
  public var resident: [String]
  public var requests: [Request]
  public var models: [ChatModel]
  public var defaultModelId: String?
  public var active: [String: Active]
  /// Conversations whose first turn did not reach the agent yet. The stored list does not have them.
  public var unlisted: [Conversation]
  public var permissionDefault: PermissionMode
  public var scratchRoot: String
  /// The temp folder Auto covers, as people type it; nil when Auto covers the Work folder only.
  public var tempRoot: String?
  /// The real top of that temp folder.
  public var tempTop: String?
  public var agentMissing: Bool
  /// Nil when the host has no Gmail.
  public var gmail: GmailState?
  public var web: WebProviders?

  public init(_ json: JSON) {
    inference = json.inference.string.flatMap(Inference.init) ?? .stopped
    loading = json.loading.array.map { load in
      let done = load.stepsDone.double, steps = load.steps.double
      return Load(
        modelId: load.modelId.string ?? "", startedAt: load.startedAt.date ?? .now,
        progress: done.flatMap { done in steps.flatMap { $0 > 0 ? min(1, done / $0) : nil } })
    }
    resident = json.resident.array.compactMap(\.modelId.string)
    requests = json.requests.array.map {
      Request(
        session: $0.session.string, phase: $0.phase.string, prefillDone: $0.prefillDone.int,
        prefillTotal: $0.prefillTotal.int, generated: $0.generated.int)
    }
    models = json.models.array.compactMap(ChatModel.init)
    defaultModelId = json.defaultModelId.string
    active = [:]
    for row in json.active.array {
      guard let id = row.conversationId.string else { continue }
      active[id] = Active(
        id: id, mode: row.mode.string.flatMap(ChatMode.init) ?? .chat, busy: row.busy.bool ?? false,
        waiting: row.waiting.bool ?? false, asks: row.asks.int ?? 0, background: row.background.bool ?? false,
        helpers: row.helpers.bool ?? false)
    }
    unlisted = json.unlisted.array.compactMap(Conversation.init)
    permissionDefault = json.permissionDefault.string.flatMap(PermissionMode.init) ?? .ask
    scratchRoot = json.scratchRoot.string ?? "~/Portato"
    tempRoot = json.tempRoot.string
    tempTop = json.tempTop.string
    gmail = json.gmail.isNull ? nil : GmailState(json.gmail)
    web = json.providers.isNull ? nil : WebProviders(json.providers)
    agentMissing = json.agent.binary.string.map { $0 != "ok" } ?? false
  }

  public func model(_ id: String?) -> ChatModel? { models.first { $0.id == id } }

  /// The models with their builds: the recommended ones in the host's order, then the others by name.
  public var families: [ModelFamily] {
    let size = { (model: ChatModel) in (model.isRecommendedBuild ? -1 : model.sizeBytes ?? .infinity, model.variant) }
    let place = { (family: ModelFamily) in
      family.builds.lazy.compactMap(\.recommendedOrder).min() ?? (family.isRecommended ? .max - 1 : .max)
    }
    return Dictionary(grouping: models, by: \.base)
      .map { ModelFamily(base: $0, builds: $1.sorted { size($0) < size($1) }) }
      .sorted { (place($0), $0.base.lowercased(), $0.base) < (place($1), $1.base.lowercased(), $1.base) }
  }

  /// The temp folder that Auto covers beside the Work folder `cwd`: none when that folder holds it.
  /// The confirm for Auto must name it, and `ThreadStore.setPermissionMode` must send it.
  public func tempFolder(for cwd: String?) -> String? {
    guard let tempRoot else { return nil }
    guard let tempTop, let cwd else { return tempRoot }
    return tempTop == cwd || tempTop.hasPrefix(cwd.hasSuffix("/") ? cwd : cwd + "/") ? nil : tempRoot
  }

  public func waitingCount(_ mode: ChatMode) -> Int {
    active.values.count { $0.mode == mode && $0.waiting }
  }
}
