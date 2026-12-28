import Foundation
import Observation
import PortatoKit

/// The engine of the app and of each extension: the device first, then the model that the person picked.
@MainActor @Observable
public final class LiveWritingEngine: WritingEngine {
  public let settings: SettingsStore
  public let keys: KeyVault
  public let vault: HostVault

  /// Portato on this Mac. Nil on an iPhone.
  public let localPortato: LocalPortato?

  private struct ModelName: Equatable {
    var name: String
    var build: String?
  }

  /// The names that the lists of the companies and the computers gave, by the id of a model.
  private var modelNames: [String: ModelName] = [:]
  /// The model that answers on each computer, by its id.
  private var answering: [String: ModelName] = [:]
  @ObservationIgnored private let checker: Checker
  @ObservationIgnored private let web: @Sendable (_ address: String) -> any ModelTransport
  @ObservationIgnored private var transports: [String: any ModelTransport] = [:]
  @ObservationIgnored private var computers: [String: Computer] = [:]
  @ObservationIgnored private var local: (engine: PortatoEngine, transport: LocalTransport, at: String)?
  @ObservationIgnored private let thinking = ThinkingMemory()
  @ObservationIgnored private let traits = ClaudeModel.Traits()

  private struct Computer {
    var host: SavedHost
    var connection: HostEngine
    var engine: PortatoEngine
  }

  /// The computer of ``Provider/portato``.
  private enum Place {
    case local(LocalPortato)
    case paired(SavedHost)
  }

  /// The iPhone app: `LiveWritingEngine(settings: .shared(), keys: KeyVault(), vault: .legato())`. The Mac app has also
  /// `localPortato: LocalPortato()`.
  public convenience init(
    settings: SettingsStore, keys: KeyVault, vault: HostVault, localPortato: LocalPortato? = nil
  ) {
    self.init(
      settings: settings, keys: keys, vault: vault, localPortato: localPortato, spelling: SystemSpelling(),
      web: { WebTransport(base: $0) })
  }

  /// An extension: it reads what the app stored. Of a pairing, it changes only the relay that the computer names.
  public static func forExtension() -> LiveWritingEngine {
    LiveWritingEngine(settings: .shared(), keys: KeyVault(), vault: .legato(isReadOnly: true))
  }

  init(
    settings: SettingsStore, keys: KeyVault, vault: HostVault, localPortato: LocalPortato? = nil,
    spelling: any SpellChecking, web: @escaping @Sendable (_ address: String) -> any ModelTransport
  ) {
    self.settings = settings
    self.keys = keys
    self.vault = vault
    self.localPortato = localPortato
    self.web = web
    checker = Checker(spelling: spelling)
  }

  // MARK: The model

  public var problem: WritingProblem? { problem(of: nil) }

  public func problem(of pick: EnginePick?) -> WritingProblem? {
    guard let provider = pick?.provider ?? settings.settings.provider else { return .notSetUp }
    if provider == .portato {
      #if DEBUG
        if DebugEngine.isOn { return nil }
      #endif
      switch place {
      case nil: return .notSetUp
      case .local(let portato): return portato.problem
      case .paired(let host): return vault.hasToken(for: host.id) ? nil : .notPaired(name: host.name)
      }
    }
    guard keys.has(provider) else { return .notSetUp }
    return settings.settings.consents[provider.rawValue] == nil ? .needsConsent(provider) : nil
  }

  /// The picked computer. With none picked, the only one there is.
  private var place: Place? {
    let id = settings.settings.hostId
    if let localPortato, id == LocalPortato.hostId || (id == nil && vault.hosts.isEmpty) { return .local(localPortato) }
    if let id { return vault.hosts.first { $0.id == id }.map(Place.paired) }
    return vault.hosts.count == 1 ? vault.hosts.first.map(Place.paired) : nil
  }

  public func source(of pick: EnginePick?, isCheck: Bool) -> AnswerSource? {
    guard let provider = pick?.provider ?? settings.settings.provider else { return nil }
    let choice = choice(for: provider, pick)
    let picked = isCheck ? choice.check : choice.rewrite
    guard provider == .portato else {
      let id = picked ?? provider.defaultModel(for: isCheck ? .check : .rewrite) ?? ""
      return AnswerSource(provider: provider, model: modelNames[id]?.name ?? provider.modelName(id))
    }
    func source(at id: String, _ computer: String? = nil, isByWayOfThisMac: Bool = false) -> AnswerSource {
      let model = picked.map { modelNames[$0] ?? ModelName(name: $0) } ?? answering[id]
      return AnswerSource(
        provider: .portato, model: model?.name, build: model?.build, computer: computer,
        isByWayOfThisMac: isByWayOfThisMac)
    }
    #if DEBUG
      if DebugEngine.isOn { return source(at: DebugEngine.key) }
    #endif
    switch place {
    case nil: return nil
    case .paired(let host): return source(at: host.id, host.name)
    case .local(let portato):
      let remote = portato.status.remoteName
      return source(at: LocalPortato.hostId, remote, isByWayOfThisMac: remote != nil)
    }
  }

  /// Throws the problem when there is one.
  private func model(_ pick: EnginePick? = nil) throws(WritingProblem) -> any TextModel {
    if let problem = problem(of: pick) { throw problem }
    guard let provider = pick?.provider ?? settings.settings.provider else { throw .notSetUp }
    return try model(of: provider, choice(for: provider, pick), key: nil)
  }

  /// The models of the settings, or the one of `pick`. A pick of a computer that names no model means the one that runs
  /// there, also when the person once picked another one for it.
  private func choice(for provider: Provider, _ pick: EnginePick?) -> ModelChoice {
    guard let pick, pick.model != nil || provider == .portato else { return settings.settings.choice(for: provider) }
    return ModelChoice(check: pick.model, rewrite: pick.model)
  }

  private func model(of provider: Provider, _ choice: ModelChoice, key: String?) throws(WritingProblem)
    -> any TextModel
  {
    if provider == .portato { return try portato(choice) }
    guard let key = key ?? keys.read(provider) else { throw .notSetUp }
    guard WebProblem.isUsable(key) else { throw .wrongKey(provider) }
    switch provider {
    case .openAI:
      return OpenAIModel(
        key: key, choice: choice, transport: transport(OpenAIModel.address, of: provider), memory: thinking)
    case .gemini:
      return GeminiModel(
        key: key, choice: choice, transport: transport(GeminiModel.address, of: provider), memory: thinking)
    default:
      return ClaudeModel(
        key: key, choice: choice, transport: transport(ClaudeModel.address, of: provider), memory: thinking,
        traits: traits)
    }
  }

  private func portato(_ choice: ModelChoice) throws(WritingProblem) -> PortatoModel {
    #if DEBUG
      if let own = DebugEngine.model(choice, memory: thinking, learned: learning(DebugEngine.key)) { return own }
    #endif
    switch place {
    case nil: throw .notSetUp
    case .paired(let host):
      let computer = computer(host)
      return PortatoModel(
        hostId: host.id, hostName: host.name, choice: choice,
        transport: HostTransport(engine: computer.connection, name: host.name), engine: computer.engine,
        memory: thinking)
    case .local(let portato):
      guard let endpoint = portato.endpoint() else { throw portato.closed }
      let (engine, transport) = localEngine(portato, at: endpoint)
      return PortatoModel(
        hostId: LocalPortato.hostId, hostName: endpoint.appName, placeName: endpoint.placeName, choice: choice,
        transport: transport.way(to: endpoint.remoteName), engine: engine, memory: thinking)
    }
  }

  private func transport(_ address: String, of company: Provider) -> any ModelTransport {
    if let known = transports[address] { return known }
    let new = ConsentTransport(web: web(address), company: company, settings: settings)
    transports[address] = new
    return new
  }

  /// One connection for each pairing. A new pairing with the same computer has another token.
  private func computer(_ host: SavedHost) -> Computer {
    if let known = computers[host.id], known.host.pairedAt == host.pairedAt { return known }
    let new = Computer(
      host: host, connection: vault.engine(for: host), engine: PortatoEngine(learned: learning(host.id)))
    computers[host.id] = new
    return new
  }

  /// Portato starts its engine again at another address, and then the engine can have other models, or be the one of
  /// another computer. So what it said before does not count.
  private func localEngine(_ portato: LocalPortato, at endpoint: LocalPortato.Endpoint) -> (
    PortatoEngine, LocalTransport
  ) {
    if let local, local.at == endpoint.address { return (local.engine, local.transport) }
    let transport = local?.transport ?? LocalTransport(portato: portato)
    let engine = PortatoEngine(
      start: { portato.endpoint()?.startModel }, learned: learning(LocalPortato.hostId))
    answering[LocalPortato.hostId] = nil
    local = (engine, transport, endpoint.address)
    return (engine, transport)
  }

  /// Keeps the names for ``source(of:)``.
  private func learning(_ computer: String) -> @Sendable (PortatoEngine.Facts) -> Void {
    { [weak self] facts in Task { @MainActor in self?.learn(facts, of: computer) } }
  }

  private func learn(_ facts: PortatoEngine.Facts, of computer: String) {
    let rows = facts.rows.map { (id: $0.id, name: ModelName(name: $0.name, build: $0.build)) }
    let name = rows.first { $0.id == facts.answering }?.name
    if answering[computer] != name { answering[computer] = name }
    remember(rows)
  }

  private func remember(_ names: [(id: String, name: ModelName)]) {
    let new = names.filter { modelNames[$0.id] != $0.name }
    for (id, name) in new { modelNames[id] = name }
  }

  // MARK: Work

  /// Reads what another process stored. A sheet can stay open while the person sets something right in the app.
  private func reload() {
    settings.reload()
    keys.reload()
    vault.reload()
  }

  public func check(_ text: String) -> AsyncThrowingStream<CheckResult, any Error> {
    reload()
    let settings = settings.settings
    var model: (any TextModel)?
    var problem: WritingProblem?
    do { model = try self.model() } catch { problem = error }
    return checker.check(text, rules: CheckRules(settings), words: settings.words, model: model, problem: problem)
  }

  public func dismiss(_ correction: Correction) { checker.dismiss(correction) }

  public func run(_ action: WritingAction, on text: String, not earlier: [String], with options: RunOptions)
    -> AsyncThrowingStream<String, any Error>
  {
    reload()
    do {
      return Rewriter.run(
        action, on: text, not: earlier, settings: settings.settings, options: options, model: try model(options.by))
    } catch {
      return AsyncThrowingStream { $0.finish(throwing: error) }
    }
  }

  public func warmUp() {
    reload()
    guard settings.settings.provider == .portato, problem == nil else { return }
    switch place {
    case nil: return
    case .local(let portato):
      guard let endpoint = portato.endpoint() else { return }
      let (engine, transport) = localEngine(portato, at: endpoint)
      Task { _ = try? await engine.facts(transport) }
    case .paired(let host):
      let computer = computer(host)
      let transport = HostTransport(engine: computer.connection, name: host.name)
      Task {
        // Not `try?`: the ping gives nil for an engine that runs. A computer that is away is not called three times,
        // because the first real request would wait for that.
        do { _ = try await computer.connection.ping() } catch { return }
        _ = try? await computer.engine.facts(transport)
        await computer.connection.warmUp()
      }
    }
  }

  public func models(of provider: Provider) async throws -> [ModelInfo] {
    let models = try await model(of: provider, settings.settings.choice(for: provider), key: nil).models()
    remember(models.map { ($0.id, ModelName(name: $0.name, build: $0.build)) })
    return models
  }

  public func test(key: String, for provider: Provider) async throws {
    guard provider.needsKey else { throw WritingProblem.notSetUp }
    let key = key.trimmingCharacters(in: .whitespacesAndNewlines)
    _ = try await model(of: provider, ModelChoice(), key: key).models()
  }
}
