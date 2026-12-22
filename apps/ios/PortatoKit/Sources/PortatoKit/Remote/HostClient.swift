import Foundation
import Network

/// Opens the connections of one paired host with this device's token.
struct HostClient: Sendable {
  private static let pingLimit = Duration.seconds(5)
  private static let maxMessage = 48 * 1024 * 1024

  let dialer: HostDialer
  /// Nil when the Keychain has no token for the host: only a new pairing helps then.
  let credentials: DeviceCredentials?

  private func headers() async throws(LinkFailure) -> [(String, String)] {
    guard let credentials else { throw LinkFailure(problem: .notPaired) }
    return await credentials.headers
  }

  /// The message connection for ``ControlChannel``.
  func openControl() async throws(LinkFailure) -> (link: any MessageLink, path: LinkPath) {
    let headers = try await headers()
    return try await openControl(try await dialer.reach(), headers: headers)
  }

  /// The same connection without the relay, or nil when the host has no direct way now.
  func openDirect() async -> (any MessageLink)? {
    guard let headers = try? await headers(), let reached = await dialer.reachDirect() else {
      return nil
    }
    return try? await openControl(reached, headers: headers).link
  }

  private func openControl(_ reached: HostDialer.Reached, headers: [(String, String)])
    async throws(LinkFailure)
    -> (link: any MessageLink, path: LinkPath)
  {
    let http = HTTPLink(wire: reached.wire, host: reached.route.hostHeader)
    let ping = Task { await Self.ping(http, headers: headers) }
    do {
      let wire = try await dialer.open(
        reached.route, webSocket: WebSocketLink.options(headers: headers, maxMessage: Self.maxMessage))
      // The streams ask for views by what this ping says, so it must land before they open.
      if case .success(let ping) = await ping.value { await dialer.learned(ping) }
      http.close()
      return (WebSocketLink(wire: wire, content: .text), reached.route.path)
    } catch {
      defer { http.close() }
      switch await ping.value {
      case .failure(let failure): throw failure
      case .success(let ping):
        await dialer.learned(ping)
        throw await Self.refusal(http, scope: ping.scope) ?? error
      }
    }
  }

  /// Why a host that knows this device did not open the control connection. Network.framework hides the status of a
  /// refused upgrade.
  private static func refusal(_ http: HTTPLink, scope: RemoteScope) async -> LinkFailure? {
    if scope != .control { return LinkFailure(problem: .controlOff) }
    let request = HTTPRequest(method: "GET", path: HostIdentity.path)
    guard let answer = try? await http.send(request, maxBody: HostIdentity.maxBody, limit: pingLimit), answer.isOK
    else {
      return nil
    }
    let shared = answer.json.capabilities.array.compactMap(\.string)
    if shared.isEmpty { return LinkFailure(problem: .sharingOff) }
    return shared.contains(RemoteScope.control.rawValue) ? nil : LinkFailure(problem: .controlOff)
  }

  /// Tells the host this device's name, and asks for the host's name and relay again.
  func refresh() async {
    guard let headers = try? await headers(), let reached = try? await dialer.reach() else {
      return
    }
    let http = HTTPLink(wire: reached.wire, host: reached.route.hostHeader)
    if case .success(let ping) = await Self.ping(http, headers: headers) { await dialer.learned(ping) }
    http.close()
  }

  /// Ends this device's pairing on the host. One that is away keeps its row for this device until the next pairing.
  func unpair() async { _ = await change("DELETE", "/remote/pair") }

  /// Where and how the host reaches this device while the app is closed.
  func setPush(_ registration: JSON) async -> PushAnswer {
    switch await status("PUT", "/remote/push", registration) {
    case .some(200..<300): .taken
    case 503: .noKeychain
    default: .notTaken
    }
  }
  func endPush() async -> Bool { await change("DELETE", "/remote/push") }

  private func change(_ method: String, _ path: String) async -> Bool {
    await status(method, path).map { (200..<300).contains($0) } ?? false
  }

  private func status(_ method: String, _ path: String, _ body: JSON? = nil) async -> Int? {
    guard let headers = try? await headers(), let reached = try? await dialer.reach() else { return nil }
    let http = HTTPLink(wire: reached.wire, host: reached.route.hostHeader)
    defer { http.close() }
    let request = HTTPRequest.json(method, path, headers: headers, body: body)
    return (try? await http.send(request, limit: Self.pingLimit))?.status
  }

  private static func ping(_ http: HTTPLink, headers: [(String, String)]) async -> Result<HostPing, LinkFailure> {
    let request = HTTPRequest(method: "GET", path: "/remote/ping", headers: headers)
    let askedAt = ContinuousClock.now
    guard let answer = try? await http.send(request, limit: pingLimit) else {
      return .failure(LinkFailure(problem: .unreachable))
    }
    if answer.status == 401 { return .failure(LinkFailure(problem: .notPaired)) }
    guard answer.isOK, var ping = HostPing(answer.json) else { return .failure(LinkFailure(problem: .unreachable)) }
    ping.askedAt = askedAt
    return .success(ping)
  }
}
