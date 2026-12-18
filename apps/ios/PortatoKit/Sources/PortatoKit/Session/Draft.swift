import Observation

/// Text and files that are not sent yet.
@MainActor @Observable
public final class Draft {
  public var text = ""
  public var attachments: [Attachment] = []
  /// Nil keeps the mode that the conversation has.
  public var plan: Bool?
  /// Groups of files that the app reads now.
  public var reads = 0
  /// A message or a stop is on its way. The page can go and come back meanwhile.
  public var isSending = false
  /// Why the last file was not added.
  public var problem: String?
  public var hasText: Bool { !text.allSatisfy(\.isWhitespace) }
  public var isEmpty: Bool { !hasText && attachments.isEmpty }
  public var isFull: Bool { attachments.count >= Attachment.maxPerMessage }
  public var uploads: [Upload] { attachments.compactMap(\.upload) }
  /// What Chat says about files that only Work takes.
  public var chatProblem: String? {
    let held = uploads.filter { $0.state == .held }
    return held.count > 1 ? "Chat cannot take \(held.count) of these files, but Work can." : held.first?.chatProblem
  }

  public init() {}

  /// A message that is on its way. What the person writes meanwhile is the next draft.
  public struct Sent {
    public let text: String
    public let attachments: [Attachment]
    public let plan: Bool?

    public init(text: String, attachments: [Attachment], plan: Bool?) {
      self.text = text
      self.attachments = attachments
      self.plan = plan
    }
  }

  public func take() -> Sent {
    defer { (text, attachments, plan) = ("", [], nil) }
    return Sent(text: text, attachments: attachments, plan: plan)
  }

  /// Puts back a message that did not go, before the text that came after it.
  public func giveBack(_ sent: Sent) {
    text = text.isEmpty ? sent.text : sent.text + "\n" + text
    attachments = sent.attachments + attachments
    if plan == nil { plan = sent.plan }
  }

  /// The text of a message that came back, for example from a rewind.
  public func giveBack(_ text: String) { giveBack(Sent(text: text, attachments: [], plan: nil)) }

  /// Takes the text and the files of another draft after its own. Files that do not fit stay there.
  public func takeOver(_ other: Draft) {
    text = [self, other].filter(\.hasText).map(\.text).joined(separator: "\n\n")
    let room = max(0, Attachment.maxPerMessage - attachments.count)
    attachments += other.attachments.prefix(room)
    let left = Array(other.attachments.dropFirst(room))
    (other.text, other.attachments, other.problem) = ("", left, nil)
    problem = left.isEmpty ? nil : "Up to 4 files or folders per message. \(left.count) stayed in Chat."
  }
}
