import PortatoKit
import SwiftUI

enum Route: Hashable {
  case conversation(String)
  case new(ChatMode)
}

/// Text and pictures that are not sent yet.
@Observable
final class Draft {
  var text = ""
  var images: [PreparedImage] = []
  /// Nil keeps the mode that the conversation has.
  var plan: Bool?
  var isEmpty: Bool { text.allSatisfy(\.isWhitespace) && images.isEmpty }

  /// A message that is on its way. What the person writes meanwhile is the next draft.
  struct Sent {
    let text: String
    let images: [PreparedImage]
    let plan: Bool?
  }

  func take() -> Sent {
    defer { (text, images, plan) = ("", [], nil) }
    return Sent(text: text, images: images, plan: plan)
  }

  /// Puts back a message that did not go, before the text that came after it.
  func giveBack(_ sent: Sent) {
    text = text.isEmpty ? sent.text : sent.text + "\n" + text
    images = Array((sent.images + images).prefix(PreparedImage.maxPerMessage))
    if plan == nil { plan = sent.plan }
  }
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

  func draft(_ key: String) -> Draft {
    if let draft = drafts[key] { return draft }
    let draft = Draft()
    drafts[key] = draft
    return draft
  }

  func path(_ mode: ChatMode) -> Binding<[Route]> {
    Binding(
      get: { mode == .chat ? self.chat : self.work },
      set: { if mode == .chat { self.chat = $0 } else { self.work = $0 } })
  }

  func open(_ route: Route, in mode: ChatMode) { path(mode).wrappedValue = [route] }
}
