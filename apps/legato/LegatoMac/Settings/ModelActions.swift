import LegatoKit
import PortatoKit

extension DeskModel {
  var source: ModelSource? { settings.source(hosts: vault.hosts.map(\.id)) }

  /// Only for a click of the person on `source`, and only when ``isAllowed(_:)`` says yes: the next text goes there.
  func pick(_ source: ModelSource) {
    settings.pick(source)
    tidyCompare()
  }

  /// The person's own computer is no company, so there is nothing to allow.
  func isAllowed(_ provider: Provider) -> Bool { !provider.needsKey || settings.consents[provider.rawValue] != nil }

  func allow(_ provider: Provider, _ isAllowed: Bool = true) {
    settings.consents[provider.rawValue] = isAllowed ? .now : nil
  }

  /// Takes the OK away too. A new key can be there for another account, and it must not make the company the model
  /// without a question.
  func removeKey(of provider: Provider) {
    keys.remove(provider)
    allow(provider, false)
  }

  func paired(_ host: SavedHost) { pick(.paired(host.id)) }

  /// Ends the pairing on the computer too, when it answers.
  func forget(_ host: SavedHost) {
    let engine = vault.engine(for: host)
    Task { _ = try? await engine.send("DELETE", "/remote/pair") }
    vault.forget(host.id)
    // Never another computer without a click: the texts would go there.
    if settings.hostId == host.id { settings.use(LocalPortato.hostId) }
  }

  func setModel(_ id: String?, _ path: WritableKeyPath<ModelChoice, String?>, of provider: Provider) {
    var choice = settings.choice(for: provider)
    choice[keyPath: path] = id
    settings.models[provider.rawValue] = choice
    tidyCompare()
  }

  /// What keeps a model from its answer, for a view. Portato opens and closes outside of Legato: only `portato` sees it
  /// and draws the view again.
  func problem(of pick: EnginePick? = nil, _ portato: PortatoWatch) -> WritingProblem? {
    _ = portato.state
    return engine.problem(of: pick)
  }

  /// The person has done all that an answer needs, as far as Legato knows without a request.
  func isModelReady(_ portato: PortatoWatch) -> Bool { problem(portato) == nil }

  // MARK: Compare

  static let mostCompared = 3

  /// The same model twice says nothing new.
  func isFirst(_ pick: EnginePick) -> Bool {
    if pick.provider == .portato { return settings.provider == .portato }
    return pick.provider == settings.provider && engine.source(of: pick) == engine.source(of: nil)
  }

  func compare(with pick: EnginePick) {
    guard settings.mac.comparesWith.count < Self.mostCompared, !settings.mac.comparesWith.contains(pick),
      !isFirst(pick)
    else { return }
    settings.mac.comparesWith.append(pick)
  }

  private func tidyCompare() {
    let picks = settings.mac.comparesWith.filter { !isFirst($0) }
    if picks != settings.mac.comparesWith { settings.mac.comparesWith = picks }
  }
}
