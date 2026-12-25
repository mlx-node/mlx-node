import LegatoKit

/// Where the model of the person runs.
enum ModelSource: Hashable {
  case thisMac
  /// The id of a paired computer.
  case paired(String)
  case company(Provider)
}

extension WritingSettings {
  /// The source that the engine uses, by its rule. `hosts` are the ids of the paired computers.
  func source(hosts: [String]) -> ModelSource? {
    guard let provider else { return nil }
    guard provider == .portato else { return .company(provider) }
    guard let hostId else { return hosts.isEmpty ? .thisMac : hosts.count == 1 ? .paired(hosts[0]) : nil }
    if hostId == LocalPortato.hostId { return .thisMac }
    return hosts.contains(hostId) ? .paired(hostId) : nil
  }

  mutating func pick(_ source: ModelSource) {
    switch source {
    case .thisMac: use(LocalPortato.hostId)
    case .paired(let id): use(id)
    case .company(let provider): return self.provider = provider
    }
    provider = .portato
    // One computer has one model in it, and that one gives the first answer now.
    mac.comparesWith.removeAll { $0.provider == .portato }
  }

  /// A model is picked by its name on one computer. The next one starts with the model that runs there.
  mutating func use(_ hostId: String?) {
    guard self.hostId != hostId else { return }
    models[Provider.portato.rawValue] = nil
    self.hostId = hostId
  }
}
