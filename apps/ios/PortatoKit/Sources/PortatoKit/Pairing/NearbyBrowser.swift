import Foundation
import Network
import Observation

/// The hosts on this network, while `start` runs.
@MainActor @Observable
public final class NearbyBrowser {
  public private(set) var hosts: [NearbyHost] = []
  /// The person did not let the app look at the local network.
  public private(set) var isDenied = false

  @ObservationIgnored private var browser: NWBrowser?
  @ObservationIgnored private var restart: Task<Void, Never>?
  /// `kDNSServiceErr_PolicyDenied`
  private static let policyDenied: DNSServiceErrorType = -65570

  public init() {}

  public func start() {
    guard browser == nil else { return }
    let browser = BonjourHosts.browser()
    self.browser = browser
    browser.stateUpdateHandler = { [weak self] state in MainActor.assumeIsolated { self?.follow(state) } }
    browser.browseResultsChangedHandler = { [weak self] results, _ in
      MainActor.assumeIsolated { self?.show(results) }
    }
    browser.start(queue: .main)
  }

  public func stop() {
    restart?.cancel()
    restart = nil
    browser?.cancel()
    browser = nil
    hosts = []
  }

  private func follow(_ state: NWBrowser.State) {
    switch state {
    case .ready: isDenied = false
    case .waiting(let error): isDenied = error == .dns(Self.policyDenied)
    case .failed(let error):
      isDenied = error == .dns(Self.policyDenied)
      stop()
      restart = Task { [weak self] in
        do { try await Task.sleep(for: .seconds(1)) } catch { return }
        self?.start()
      }
    default: break
    }
  }

  private func show(_ results: Set<NWBrowser.Result>) {
    var known: [String: NearbyHost] = [:]
    for result in results {
      if let found = BonjourHosts.found(result) { known[found.host.id] = found.host }
    }
    hosts = known.values.sorted { ($0.name.lowercased(), $0.id) < ($1.name.lowercased(), $1.id) }
  }
}
