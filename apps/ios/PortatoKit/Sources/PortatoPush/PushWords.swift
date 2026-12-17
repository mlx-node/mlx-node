import CryptoKit
import Foundation

/// What a computer says in one push. `packages/desktop/src/remote/push.ts` writes it.
struct PushWords: Sendable, Equatable, Decodable {
  enum Operation: String, Sendable, Decodable { case show, clear }
  var v: Int
  var op: Operation
  var id: String
  var subject: String
  var kind: String?
  var mode: String?
  var needsPerson: Bool?
  var title: String?
  var body: String?
  /// The computer's name.
  var host: String?

  /// Nil unless `key` sealed the text for its own computer.
  init?(sealed: String, key: PushKey) {
    guard let data = Data(base64url: sealed), let box = try? AES.GCM.SealedBox(combined: data),
      let plain = try? AES.GCM.open(
        box, using: SymmetricKey(data: key.bytes), authenticating: Data("portato-push-1:\(key.host)".utf8)),
      let words = try? JSONDecoder().decode(Self.self, from: plain), words.v == 1
    else { return nil }
    self = words
  }
}

extension PushKey {
  /// The collapse id that the computer gives to the pushes of a subject. iOS uses it as the notification's identifier.
  public func tag(_ subject: String) -> String {
    let code = HMAC<SHA256>.authenticationCode(
      for: Data("portato-push-subject:\(subject)".utf8), using: SymmetricKey(data: bytes))
    return Data(Data(code).prefix(24)).base64url
  }
}
