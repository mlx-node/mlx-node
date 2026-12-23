import Foundation
import UserNotifications

/// Which subject of which computer a notification is about.
public struct PushNotice: Sendable, Equatable {
  /// Also the category of the notification.
  public enum Role: String, Sendable, CaseIterable {
    case request, end
    /// A message of Personal. It has the buttons Done and Later.
    case tell
    /// Several messages of Personal in one, after a night.
    case tells
    /// The request no longer waits.
    case clear
  }
  public var host: String
  /// A conversation's id, ``images``, ``personal``, `download:` and a job, or `tell:` and a message of Personal.
  public var subject: String
  public var id: String
  public var kind: String?
  /// The mode of the conversation.
  public var mode: String?
  public var role: Role

  /// The subject of the Images page.
  public static let images = "images"
  public var isDownload: Bool { subject.hasPrefix("download:") }
  /// The subject of the thread of Personal.
  public static let personal = "personal"
  private static let tellPrefix = "tell:"
  /// Several messages of one night have this in the place of an id.
  private static let held = "held"
  /// It belongs to Personal: a message, or the end of an answer in its thread.
  public var isPersonal: Bool { subject == Self.personal || subject.hasPrefix(Self.tellPrefix) }
  /// The message of Personal that it tells. Its id goes into the path of a route, so it has only letters, digits, `_`
  /// and `-`.
  public var messageId: String? {
    guard role == .tell else { return nil }
    let id = subject.dropFirst(Self.tellPrefix.count)
    let isId = id.unicodeScalars.allSatisfy { scalar in
      scalar == "_" || scalar == "-" || scalar.isASCII && (Character(scalar).isLetter || Character(scalar).isNumber)
    }
    return isId && (1...64).contains(id.count) ? String(id) : nil
  }

  public init(host: String, subject: String, id: String, kind: String? = nil, mode: String? = nil, role: Role) {
    self.host = host
    self.subject = subject
    self.id = id
    self.kind = kind
    self.mode = mode
    self.role = role
  }

  private init(_ words: PushWords, host: String) {
    self.init(
      host: host, subject: words.subject, id: words.id, kind: words.kind, mode: words.mode, role: Self.role(words))
  }

  /// A message of Personal can need the person too, but it is no request of a conversation.
  private static func role(_ words: PushWords) -> Role {
    if words.op == .clear { return .clear }
    if words.subject.hasPrefix(tellPrefix) { return words.subject == tellPrefix + held ? .tells : .tell }
    return words.needsPerson == true ? .request : .end
  }

  /// From a payload as it came, or from a notification that the extension filled.
  public init?(_ userInfo: [AnyHashable: Any], category: String = "", keys: [PushKey]) {
    if let role = Role(rawValue: category), let host = userInfo["host"] as? String,
      let subject = userInfo["subject"] as? String, let id = userInfo["id"] as? String
    {
      self.init(
        host: host, subject: subject, id: id, kind: userInfo["kind"] as? String, mode: userInfo["mode"] as? String,
        role: role)
    } else if let (words, key) = Self.opened(userInfo, keys: keys) {
      self.init(words, host: key.host)
    } else {
      return nil
    }
  }

  private static func opened(_ userInfo: [AnyHashable: Any], keys: [PushKey]) -> (PushWords, PushKey)? {
    guard let sealed = userInfo["p"] as? String else { return nil }
    for key in keys { if let words = PushWords(sealed: sealed, key: key) { return (words, key) } }
    return nil
  }

  /// The notification with the computer's own words. Without a key that fits, it keeps the service's words.
  public static func fill(_ original: UNNotificationContent, keys: [PushKey]) -> UNNotificationContent {
    guard let (words, key) = opened(original.userInfo, keys: keys),
      let content = original.mutableCopy() as? UNMutableNotificationContent
    else { return original }
    let notice = PushNotice(words, host: key.host)
    if notice.role != .clear {
      if let title = words.title, !title.isEmpty { content.title = title }
      if let body = words.body, !body.isEmpty {
        content.body = body
      } else if notice.role == .tell {
        // A reminder on time says all with its title. The service's words would not fit, and a notification needs some.
        content.body = "Reminder"
      }
      if keys.count > 1, let name = words.host { content.subtitle = name }
    }
    content.threadIdentifier = notice.host
    content.categoryIdentifier = notice.role.rawValue
    content.userInfo = [
      "host": notice.host, "subject": notice.subject, "id": notice.id, "kind": notice.kind, "mode": notice.mode,
    ].compactMapValues { $0 }
    return content
  }
}
