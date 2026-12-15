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

  func clear() {
    text = ""
    images = []
    plan = nil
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
