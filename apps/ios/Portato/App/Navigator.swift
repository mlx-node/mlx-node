import PortatoKit
import SwiftUI

enum Route: Hashable {
  case conversation(String)
  case new(ChatMode)
}

/// Text and files that are not sent yet.
@Observable
final class Draft {
  var text = ""
  var attachments: [Attachment] = []
  /// Nil keeps the mode that the conversation has.
  var plan: Bool?
  /// Groups of files that the app reads now.
  var reads = 0
  var hasText: Bool { !text.allSatisfy(\.isWhitespace) }
  var isEmpty: Bool { !hasText && attachments.isEmpty }

  /// A message that is on its way. What the person writes meanwhile is the next draft.
  struct Sent {
    let text: String
    let attachments: [Attachment]
    let plan: Bool?
  }

  func take() -> Sent {
    defer { (text, attachments, plan) = ("", [], nil) }
    return Sent(text: text, attachments: attachments, plan: plan)
  }

  /// Puts back a message that did not go, before the text that came after it.
  func giveBack(_ sent: Sent) {
    text = text.isEmpty ? sent.text : sent.text + "\n" + text
    attachments = Array((sent.attachments + attachments).prefix(Attachment.maxPerMessage))
    if plan == nil { plan = sent.plan }
  }

  /// The text of a message that came back, for example from a rewind.
  func giveBack(_ text: String) { giveBack(Sent(text: text, attachments: [], plan: nil)) }
}

/// Where the person is in one host, and the drafts of its conversations.
@Observable
final class Navigator {
  enum Tab: Hashable { case chat, work, engine }

  var tab = Tab.chat
  var chat: [Route] = []
  var work: [Route] = []
  var isPairing = false
  var isSettingsOpen = false
  @ObservationIgnored private var drafts: [String: Draft] = [:]
  @ObservationIgnored private var mails: [String: MailEdit] = [:]
  /// The last opened page for a new conversation.
  @ObservationIgnored var newPage: [ChatMode: UUID] = [:]
  /// By conversation: the text of the message that a started rewind removes.
  @ObservationIgnored var rewinding: [String: String] = [:]

  func draft(_ key: String) -> Draft {
    if let draft = drafts[key] { return draft }
    let draft = Draft()
    drafts[key] = draft
    return draft
  }

  func edit(_ mail: MailAsk, in conversation: String) -> MailEdit {
    let key = conversation + "/" + mail.call
    if let edit = mails[key] { return edit }
    let edit = MailEdit(mail)
    mails[key] = edit
    return edit
  }

  func path(_ mode: ChatMode) -> Binding<[Route]> {
    Binding(
      get: { mode == .chat ? self.chat : self.work },
      set: { if mode == .chat { self.chat = $0 } else { self.work = $0 } })
  }

  func open(_ route: Route, in mode: ChatMode) { path(mode).wrappedValue = [route] }
}
