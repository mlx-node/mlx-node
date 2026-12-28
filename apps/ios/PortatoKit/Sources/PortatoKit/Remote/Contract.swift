import Foundation

public enum RemoteScope: String, Sendable, Codable {
  /// The models only. A host calls it "Engine only". The Portato app never pairs with it.
  case inference
  /// Chat, Work and the engine. A host calls it "Full control".
  case control
}

/// The Cloudflare path to a host away from its own network.
public struct RelayRoute: Sendable, Codable, Equatable {
  public var url: String
  public var accessKey: String
  public init(url: String, accessKey: String) {
    self.url = url
    self.accessKey = accessKey
  }
}

/// A paired host, without its token. ``HostVault`` keeps the token and the relay key in the Keychain.
public struct SavedHost: Sendable, Codable, Equatable, Identifiable {
  /// The host id: 32 hex characters, made from the host's ML-DSA-65 identity key.
  public var id: String
  public var name: String
  /// IP addresses or host names, the last good one first.
  public var addresses: [String]
  public var port: Int
  /// SHA-256 of the host's certificate, uppercase hex without separators.
  public var fingerprint: String
  public var identityPublicKeyPem: String
  /// `mac`, `rtx-spark`, `dgx-spark`, `device`.
  public var deviceKind: String?
  public var hasRelay: Bool
  public var pairedAt: Date

  public init(
    id: String, name: String, addresses: [String], port: Int, fingerprint: String, identityPublicKeyPem: String,
    deviceKind: String?, hasRelay: Bool, pairedAt: Date
  ) {
    self.id = id
    self.name = name
    self.addresses = addresses
    self.port = port
    self.fingerprint = fingerprint
    self.identityPublicKeyPem = identityPublicKeyPem
    self.deviceKind = deviceKind
    self.hasRelay = hasRelay
    self.pairedAt = pairedAt
  }
}

public enum LinkPath: Sendable, Equatable { case direct, relay }

public enum LinkProblem: Sendable, Equatable {
  /// No answer on the network, and none over the relay.
  case unreachable
  /// The relay answered, and the host is not connected to it.
  case hostOffline
  /// Remote access is off on the host.
  case sharingOff
  /// The host shares its engine only now.
  case controlOff
  /// The host does not know this device any more.
  case notPaired
  /// The certificate or the identity is not the one from the pairing.
  case identityChanged

  /// A short wait can bring the link back.
  var canPass: Bool { self == .unreachable || self == .hostOffline }
}

public enum LinkState: Sendable, Equatable {
  case connecting
  case online(LinkPath)
  /// `retryAt` is nil when only a person can fix the problem.
  case offline(LinkProblem, retryAt: Date?)

  public var isOnline: Bool { if case .online = self { true } else { false } }
}

public enum RemoteError: Error, Sendable, Equatable {
  /// The call did not reach the host.
  case disconnected
  /// The link went down after a change was sent. The host may have done it.
  case unknownOutcome
  case timeout
  /// The host refused: its fixed sentence, its code and its reason code.
  case refused(message: String, code: String, reason: String?, status: Int)

  public var message: String {
    switch self {
    case .disconnected: "The host is not connected."
    case .unknownOutcome: "The connection was lost. Check the conversation before you send it again."
    case .timeout: "The host did not answer in time."
    case .refused(let message, _, _, _): message
    }
  }
  public var reason: String? { if case .refused(_, _, let reason, _) = self { reason } else { nil } }
}

public enum StreamTopic: Sendable, Equatable {
  /// `state` and `conversations-changed` events.
  case host
  /// The events of one conversation, `sync` first. With `views` they also have the views of its answers, from a host
  /// that builds them.
  case conversation(String, views: Bool = true)
  /// `runtime` events, about one per second.
  case live
  /// The picture runs. The first event has everything. Only for a host that answered `/api/images/state`.
  case images
}

/// The link to one paired host. It reconnects by itself, and it opens each stream again after a reconnect.
public protocol HostChannel: AnyObject, Sendable {
  /// The current state first, then each change.
  func states() async -> AsyncStream<LinkState>
  func start() async
  /// Closes the link, for example when the app goes to the background. A call that changes something keeps it open for
  /// a short time, until the host answers. The streams stay; `start` opens them again.
  func pause() async
  /// Ends the link and every stream. The channel cannot start again.
  func stop() async
  /// Connects now instead of after the retry delay, or checks that an open link still answers.
  func wake() async
  /// `path` is a dashboard route with its query, such as `/api/chat/conversations?mode=work`. The result is the body.
  func call(_ method: String, _ path: String, _ body: JSON?) async throws(RemoteError) -> JSON
  /// The events of `topic`. The stream ends only with ``stop()``; end the reading task to close it.
  func stream(_ topic: StreamTopic) async -> AsyncStream<JSON>
}
