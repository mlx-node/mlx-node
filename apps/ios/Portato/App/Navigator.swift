import PortatoKit
import PortatoPush
import SwiftUI

/// What one mode shows.
enum Page: Hashable {
  case new
  case conversation(String)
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
  /// A message or a stop is on its way. The page can go and come back meanwhile.
  var isSending = false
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

/// One navigator for each paired computer, so that a change of computer loses no draft.
final class Navigators {
  private var byHost: [String: Navigator] = [:]

  func of(_ session: HostSession) -> Navigator {
    if let navigator = byHost[session.id] { return navigator }
    let navigator = Navigator(host: session.isDemo ? nil : session.id)
    byHost[session.id] = navigator
    return navigator
  }

  /// Forgets what belongs to other computers.
  func keep(_ hosts: [String]) { byHost = byHost.filter { hosts.contains($0.key) } }
}

/// Where the person is in one host, and the drafts of its conversations.
@Observable
final class Navigator {
  enum Area: Hashable {
    case mode(ChatMode), images, engine
  }

  /// The mode of the sidebar's list. The app opens in the last one.
  private(set) var mode: ChatMode
  private(set) var area: Area
  private var pages: [ChatMode: Page] = [:]
  var isSidebarOpen = false
  /// Where the next Work conversation works.
  private(set) var place: WorkPlace
  var isPairing = false
  var isSettingsOpen = false
  /// Nil in the demo: this device then keeps neither the mode nor the folder.
  private let host: String?
  @ObservationIgnored private var drafts: [String: Draft] = [:]
  @ObservationIgnored private var mails: [String: MailEdit] = [:]
  /// How often the person began something new in a mode. A first message that is on its way belongs to one beginning.
  @ObservationIgnored private(set) var beginnings: [ChatMode: Int] = [:]
  /// By conversation: the text of the message that a started rewind removes.
  @ObservationIgnored var rewinding: [String: String] = [:]

  init(host: String?) {
    self.host = host
    let last = host == nil ? nil : UserDefaults.standard.string(forKey: Self.modeKey)
    let mode = last.flatMap(ChatMode.init) ?? .chat
    (self.mode, area, place) = (mode, .mode(mode), host.map(WorkPlace.last) ?? .none)
  }

  private static let modeKey = "lastMode"

  func page(_ mode: ChatMode) -> Page { pages[mode] ?? .new }

  /// Puts a page in the place of the one that its mode shows. The person stays where they are.
  func open(_ page: Page, in mode: ChatMode) { pages[mode] = page }

  /// Goes to a page.
  func go(to page: Page, in mode: ChatMode) {
    beginnings[mode, default: 0] += 1
    pages[mode] = page
    pick(.mode(mode))
    isSidebarOpen = false
  }

  /// Goes to what a notification is about, also from a sheet that is open.
  func go(to notice: PushNotice) {
    (isPairing, isSettingsOpen, isSidebarOpen) = (false, false, false)
    if notice.subject == PushNotice.images {
      pick(.images)
    } else if notice.isDownload {
      pick(.engine)
    } else {
      let mode = notice.mode.flatMap(ChatMode.init) ?? .chat
      if page(mode) != .conversation(notice.subject) || area != .mode(mode) {
        go(to: .conversation(notice.subject), in: mode)
      }
    }
  }

  /// The subject of the notifications that the page on the screen answers; nil while something covers it.
  var subject: String? {
    guard !isPairing, !isSettingsOpen, !isSidebarOpen else { return nil }
    switch area {
    case .images: return PushNotice.images
    case .engine: return nil
    case .mode(let mode): if case .conversation(let id) = page(mode) { return id } else { return nil }
    }
  }

  func pick(_ area: Area) {
    self.area = area
    guard case .mode(let mode) = area else { return }
    self.mode = mode
    if host != nil { UserDefaults.standard.set(mode.rawValue, forKey: Self.modeKey) }
  }

  func choose(_ place: WorkPlace) {
    beginnings[.work, default: 0] += 1
    self.place = place
    if let host { place.save(on: host) }
  }

  /// The place of a person who has not chosen one: that of the newest Work conversation, as on the desktop.
  func settlePlace(_ work: [Conversation]?) {
    guard place == .none, let work else { return }
    let newest = work.first
    place = newest.flatMap { $0.noFolder || $0.cwdProblem != nil ? nil : $0.cwd }.map(WorkPlace.folder) ?? .noFolder
  }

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
}
