import PortatoKit
import PortatoPush
import SwiftUI

/// What one mode shows.
enum Page: Hashable {
  case new
  case conversation(String)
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
    case personal, mode(ChatMode), images, engine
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
  /// The view that covers everything else.
  var openView: OpenView?
  /// Nil in the demo: this device then keeps neither the mode nor the folder.
  private let host: String?
  @ObservationIgnored private var drafts: [String: Draft] = [:]
  @ObservationIgnored private var mails: [String: MailEdit] = [:]
  /// How often the person began something new in a mode. A first message that is on its way belongs to one beginning.
  @ObservationIgnored private(set) var beginnings: [ChatMode: Int] = [:]
  /// By conversation: the text of the message that a started rewind removes.
  @ObservationIgnored var rewinding: [String: String] = [:]
  /// A notification of Personal that the person opened. Its page goes there and takes it.
  struct Opened: Equatable {
    /// Two taps on the same notification are two.
    var number: Int
    /// Nil for the messages of a night, and for the end of an answer.
    var message: String?
    /// It told several messages.
    var isNews: Bool
  }
  var opened: Opened?
  @ObservationIgnored private var taps = 0
  /// The person sees the end of Personal's thread, where a new message comes. The page says it.
  var seesPersonal = false
  /// How many sheets and pickers are open above the page, from the message box and what stands with it.
  var covers = 0

  init(host: String?) {
    self.host = host
    let last = host == nil ? nil : UserDefaults.standard.string(forKey: Self.modeKey)
    let mode = ChatMode.listed.first { $0.rawValue == last } ?? .chat
    area = last == ChatMode.personal.rawValue ? .personal : .mode(mode)
    (self.mode, place) = (mode, host.map(WorkPlace.last) ?? .none)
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
    uncover()
    if notice.isPersonal {
      taps += 1
      opened = Opened(number: taps, message: notice.messageId, isNews: notice.role == .tells)
      pick(.personal)
    } else if notice.subject == PushNotice.images {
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

  /// Closes what covers the page.
  func uncover() { (isPairing, isSettingsOpen, isSidebarOpen, openView) = (false, false, false, nil) }

  /// The subject of the notifications that the page on the screen answers; nil while something covers it.
  var subject: String? {
    guard !isPairing, !isSettingsOpen, !isSidebarOpen, openView == nil else { return nil }
    switch area {
    case .personal: return seesPersonal ? PushNotice.personal : nil
    case .images: return PushNotice.images
    case .engine: return nil
    case .mode(let mode): if case .conversation(let id) = page(mode) { return id } else { return nil }
    }
  }

  func pick(_ area: Area) {
    self.area = area
    let last: ChatMode
    switch area {
    case .personal: last = .personal
    case .mode(let mode): (self.mode, last) = (mode, mode)
    case .images, .engine: return
    }
    if host != nil { UserDefaults.standard.set(last.rawValue, forKey: Self.modeKey) }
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
    let draft = Draft(tracksPaste: key == Self.personalKey)
    drafts[key] = draft
    return draft
  }

  func newDraft(_ mode: ChatMode) -> Draft { draft("new-\(mode.rawValue)") }

  private static let personalKey = "personal"
  /// The message to Personal. It belongs to no session, because the computer picks one.
  var personalDraft: Draft { draft(Self.personalKey) }

  /// Forgets the draft of a deleted conversation and returns its uploads.
  func dropDraft(_ conversation: String) -> [Upload] { drafts.removeValue(forKey: conversation)?.uploads ?? [] }

  func edit(_ mail: MailAsk, in conversation: String) -> MailEdit {
    let key = conversation + "/" + mail.call
    if let edit = mails[key] { return edit }
    let edit = MailEdit(mail)
    mails[key] = edit
    return edit
  }
}

/// Counts a sheet or a picker of the message box in ``Navigator/covers`` while it is open.
private struct Covers: ViewModifier {
  let isOpen: Bool
  @Environment(Navigator.self) private var navigator
  @State private var isCounted = false

  func body(content: Content) -> some View {
    content
      .onChange(of: isOpen, initial: true) { count(isOpen) }
      .onDisappear { count(false) }
  }

  private func count(_ isOpen: Bool) {
    guard isOpen != isCounted else { return }
    isCounted = isOpen
    navigator.covers += isOpen ? 1 : -1
  }
}

extension View {
  func covers(_ isOpen: Bool) -> some View { modifier(Covers(isOpen: isOpen)) }
}
