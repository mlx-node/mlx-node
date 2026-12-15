import Foundation
import Network

/// The `_portato._tcp` services, as `packages/desktop/src/remote/mdns.ts` announces them. Anyone on the network can
/// send one, so a service only says where to look.
enum BonjourHosts {
  struct Found: Sendable, Equatable {
    var host: NearbyHost
    var endpoint: NWEndpoint
  }

  static func browser() -> NWBrowser {
    NWBrowser(for: .bonjourWithTXTRecord(type: "_portato._tcp", domain: nil), using: .tcp)
  }

  static func found(_ result: NWBrowser.Result) -> Found? {
    guard case .bonjour(let record) = result.metadata, case .service(let service, _, _, _) = result.endpoint else {
      return nil
    }
    return host(record.dictionary, service: service).map { Found(host: $0, endpoint: result.endpoint) }
  }

  static func host(_ record: [String: String], service: String) -> NearbyHost? {
    guard record["v"] == "1", let id = record["id"], HostProof.isHostId(id) else { return nil }
    let name = record["name"].flatMap { $0.isEmpty ? nil : $0 } ?? service
    let shares = record["cap"]?.split(separator: ",").contains { RemoteScope(rawValue: String($0)) != nil } ?? false
    return NearbyHost(
      id: id, name: name, deviceKind: DeviceKindLabel.kind(record["hw"]), canPair: shares || record["pair"] == "1")
  }

  /// The service of one host, when it shows in time.
  static func find(_ hostId: String, limit: Duration) async -> NWEndpoint? {
    let browser = browser()
    let first = Latch<NWEndpoint>()
    browser.browseResultsChangedHandler = { results, _ in
      for result in results {
        if let found = found(result), found.host.id == hostId { first.set(.success(found.endpoint)) }
      }
    }
    browser.stateUpdateHandler = { state in
      if case .failed(let error) = state { first.set(.failure(error)) }
    }
    browser.start(queue: DispatchQueue(label: "portato.find"))
    defer { browser.cancel() }
    return try? await within(limit) { try await first.value() }
  }
}
