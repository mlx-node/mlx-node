import Foundation

/// The APNs server that takes a token. It depends on how the app was signed.
public enum PushEnvironment: String, Sendable, Codable {
  case production, sandbox

  /// Apple's builds have no profile in the app; a build from Xcode has the one of the developer.
  public static func current() -> PushEnvironment {
    #if targetEnvironment(simulator)
      return .sandbox
    #else
      let profile = Bundle.main.url(forResource: "embedded", withExtension: "mobileprovision")
      return PushEnvironment(profile: profile.flatMap { try? Data(contentsOf: $0) })
    #endif
  }

  /// The profile is a signed envelope with a property list in plain text.
  init(profile: Data?) {
    self = .production
    guard let profile, let start = profile.range(of: Data("<?xml".utf8)),
      let end = profile.range(of: Data("</plist>".utf8), in: start.lowerBound..<profile.endIndex),
      let plist = try? PropertyListSerialization.propertyList(
        from: profile[start.lowerBound..<end.upperBound], format: nil) as? [String: Any],
      let entitlements = plist["Entitlements"] as? [String: Any]
    else { return }
    if entitlements["aps-environment"] as? String == "development" { self = .sandbox }
  }
}

/// Portato's push service: it turns the token of this device into an address that only the service can read.
protocol PushService: Sendable {
  /// Nil when the service gave none.
  func register(token: String, environment: PushEnvironment) async -> String?
  /// False when the service did not say that the address ended.
  func end(_ address: String) async -> Bool
}

public struct PushServiceClient: PushService {
  public static let home = "https://portato.si"
  private let base: String
  private let session: URLSession

  public init(base: String = home) {
    self.base = base
    let configuration = URLSessionConfiguration.ephemeral
    configuration.timeoutIntervalForRequest = 15
    configuration.httpShouldSetCookies = false
    // The system's own values tell the version of the app and the languages of the person.
    configuration.httpAdditionalHeaders = ["User-Agent": "Portato", "Accept-Language": "en"]
    session = URLSession(configuration: configuration)
  }

  func register(token: String, environment: PushEnvironment) async -> String? {
    let body: JSON = ["v": 1, "token": .string(token), "environment": .string(environment.rawValue)]
    guard let (status, answer) = await send("POST", body), status == 200, let address = answer.address.string,
      !address.isEmpty
    else { return nil }
    return address
  }

  func end(_ address: String) async -> Bool {
    let status = await send("DELETE", ["v": 1, "address": .string(address)])?.status
    // 400: not an address of this service. Another try changes nothing.
    return status == 200 || status == 400
  }

  private func send(_ method: String, _ body: JSON) async -> (status: Int, answer: JSON)? {
    guard let url = URL(string: base + "/push/register") else { return nil }
    var request = URLRequest(url: url)
    request.httpMethod = method
    request.httpBody = body.encodedData()
    request.setValue("application/json", forHTTPHeaderField: "Content-Type")
    guard let (data, response) = try? await session.data(for: request), let response = response as? HTTPURLResponse
    else { return nil }
    return (response.statusCode, (try? JSON(data: data)) ?? .null)
  }
}

/// `noKeychain`: the computer keeps a registration only sealed, and nothing can seal it there now.
enum PushAnswer: Sendable { case taken, noKeychain, notTaken }

/// A paired computer, as far as pushes need it.
protocol PushComputer: Sendable {
  /// Asks the computer whether it can reach this phone. The answer comes to ``PushRegistration/heard(_:from:)``.
  func refresh() async
  func setPush(_ registration: JSON) async -> PushAnswer
  func endPush() async -> Bool
}

extension HostClient: PushComputer {}
