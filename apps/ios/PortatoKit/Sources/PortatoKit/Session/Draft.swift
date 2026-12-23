import Observation

/// Text and files that are not sent yet.
@MainActor @Observable
public final class Draft {
  public var text = "" {
    didSet { if tracksPaste, !isGivingBack { pasted.change(from: oldValue, to: text) } }
  }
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
  /// What Chat and Personal say about files that only Work takes.
  public var chatProblem: String? { problem(in: .chat) }
  public func problem(in mode: ChatMode) -> String? {
    let held = uploads.filter { $0.state == .held }, place = mode == .personal ? "Personal" : "Chat"
    return held.count > 1
      ? "\(place) cannot take \(held.count) of these files, but Work can." : held.first?.problem(in: place)
  }

  /// Goes up when the page wants the cursor in the message box.
  public private(set) var focusAsks = 0
  /// Personal hears which parts of a message came by paste or drop.
  private let tracksPaste: Bool
  private var pasted = PastedParts()
  private var isGivingBack = false

  public init(tracksPaste: Bool = false) { self.tracksPaste = tracksPaste }

  public func focus() { focusAsks += 1 }

  /// A message that is on its way. What the person writes meanwhile is the next draft.
  public struct Sent {
    public let text: String
    public let attachments: [Attachment]
    public let plan: Bool?
    /// The parts of ``text`` that were not typed. Empty where nobody asks.
    public let pasted: [String]

    public init(text: String, attachments: [Attachment], plan: Bool?, pasted: [String] = []) {
      self.text = text
      self.attachments = attachments
      self.plan = plan
      self.pasted = pasted
    }
  }

  public func take() -> Sent {
    defer { (text, attachments, plan) = ("", [], nil) }
    return Sent(text: text, attachments: attachments, plan: plan, pasted: pasted.parts(of: text))
  }

  /// Puts back a message that did not go, before the text that came after it.
  public func giveBack(_ sent: Sent) {
    let parts = sent.pasted + pasted.parts(of: text)
    isGivingBack = true
    text = text.isEmpty ? sent.text : sent.text + "\n" + text
    isGivingBack = false
    if tracksPaste { pasted.find(parts, in: text) }
    attachments = sent.attachments + attachments
    if plan == nil { plan = sent.plan }
  }

  /// The text of a message that came back, for example from a rewind. Nobody knows what of it was typed, so a long one
  /// counts as pasted.
  public func giveBack(_ text: String) {
    let isLong = text.utf16.count > PastedParts.least
    giveBack(Sent(text: text, attachments: [], plan: nil, pasted: isLong ? [text] : []))
  }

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
