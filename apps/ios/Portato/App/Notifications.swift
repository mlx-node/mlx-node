import PortatoKit
import PortatoPush
import SwiftUI
import UserNotifications

/// The notifications of this device: the question of iOS, the tap, and the list of those that came.
@Observable
final class Notifications: NSObject, PushSystem, UNUserNotificationCenterDelegate {
  struct Subject: Equatable {
    var host: String
    var id: String
  }

  /// The one that the person tapped. ``NotificationCare`` takes it.
  var tapped: PushNotice?
  /// What the person sees now.
  @ObservationIgnored var shown: Subject?
  /// The app, once it has a window.
  @ObservationIgnored var portato: () -> Portato? = { nil }
  @ObservationIgnored private let center = UNUserNotificationCenter.current()
  @ObservationIgnored private let keys = PushKeychain()

  // MARK: iOS

  /// Before the first tap: takes the answers of iOS, and gives the messages of Personal their buttons.
  func begin() {
    center.delegate = self
    let buttons = TellButton.allCases.map { UNNotificationAction(identifier: $0.rawValue, title: $0.name) }
    center.setNotificationCategories([
      UNNotificationCategory(identifier: PushNotice.Role.tell.rawValue, actions: buttons, intentIdentifiers: [])
    ])
  }

  func permission() async -> PushPermission {
    switch await center.notificationSettings().authorizationStatus {
    case .notDetermined: .notAsked
    case .denied: .denied
    default: .allowed
    }
  }

  func ask() async -> PushPermission {
    _ = try? await center.requestAuthorization(options: [.alert, .sound])
    return await permission()
  }

  func requestToken() { UIApplication.shared.registerForRemoteNotifications() }

  /// The page on the screen has what the notification says. The thread of Personal has all of its messages, but only the
  /// link brings a new one.
  private func isShown(_ notice: PushNotice) -> Bool {
    guard notice.isPersonal else { return shown == Subject(host: notice.host, id: notice.subject) }
    guard shown == Subject(host: notice.host, id: PushNotice.personal), let session = portato()?.session else {
      return false
    }
    return session.link.isOnline || notice.messageId.map { session.personal.message($0) != nil } ?? false
  }

  // MARK: One notification

  private func notice(_ notification: UNNotification) -> PushNotice? {
    let content = notification.request.content
    return PushNotice(content.userInfo, category: content.categoryIdentifier, keys: keys.all())
  }

  /// Only while the app is in front.
  func userNotificationCenter(
    _ center: UNUserNotificationCenter, willPresent notification: UNNotification
  ) async -> UNNotificationPresentationOptions {
    let notice = notice(notification)
    if notice?.role == .clear { return [] }
    // In the app switcher and on the way out, nobody reads the page.
    guard UIApplication.shared.applicationState == .active else { return [.banner, .list, .sound] }
    // Generic words still tell a request by its level.
    let isUrgent = notification.request.content.interruptionLevel == .timeSensitive
    // The person reads the thread, but a reminder still makes itself heard.
    if let notice, isShown(notice) { return notice.role == .tell && isUrgent ? .sound : [] }
    // A reminder, a problem and a question of Personal are as urgent as a request.
    let needsPerson = notice.map { $0.role == .request || $0.role == .tell && isUrgent } ?? isUrgent
    return needsPerson ? [.banner, .list, .sound] : .list
  }

  func userNotificationCenter(
    _ center: UNUserNotificationCenter, didReceive response: UNNotificationResponse
  ) async {
    let notice = notice(response.notification)
    guard let button = TellButton(rawValue: response.actionIdentifier) else { return tapped = notice }
    // Without the key the phone was not unlocked since its start, or it forgot the computer. A vault that opens
    // before the first unlock finds nothing and starts again.
    guard let notice, keys.all().contains(where: { $0.host == notice.host }) else { return }
    await TellOutbox().press(button, on: notice, vault: portato()?.vault ?? HostVault())
  }

  // MARK: The list

  /// Removes what a `clear` push takes back. False for another push.
  func takeBack(_ payload: [AnyHashable: Any]) async -> Bool {
    guard let gone = PushNotice(payload, keys: keys.all()), gone.role == .clear else { return false }
    // The push is a notification itself, and it can come to the list a moment after the app hears of it.
    for wait in [0, 2] {
      try? await Task.sleep(for: .seconds(wait))
      await remove { notice, _ in
        // The computer can take back a message of Personal without the id of its notification.
        notice?.host == gone.host && notice?.subject == gone.subject
          && (notice?.role == .clear || notice?.id == gone.id || gone.isPersonal)
      }
    }
    return true
  }

  /// Removes what is out of date for `hosts`, the paired computers, and for the open one.
  func clean(hosts: [String], session: HostSession?) async {
    let (state, stateAt) = (session?.state, session?.stateAt ?? .distantPast)
    let (personal, personalAt) = (session?.personal.state, session?.personal.stateAt ?? .distantPast)
    await remove { notice, date in
      // No key opens it: its computer was forgotten or paired again.
      guard let notice, hosts.contains(notice.host), notice.role != .clear else { return true }
      // A message counts as read only when its card was on the screen.
      if notice.messageId == nil, isShown(notice) { return true }
      guard notice.host == session?.id else { return false }
      if notice.isPersonal { return personal.map { date < personalAt && notice.isOver(in: $0) } ?? false }
      return state.map { date < stateAt && notice.isOver(in: $0) } ?? false
    }
  }

  private func remove(_ isOut: (PushNotice?, Date) -> Bool) async {
    let out = await center.deliveredNotifications().filter { isOut(notice($0), $0.date) }
    if !out.isEmpty { center.removeDeliveredNotifications(withIdentifiers: out.map(\.request.identifier)) }
  }
}

/// Follows a tap on a notification, and keeps the list of iOS true while the app is on the screen.
struct NotificationCare: ViewModifier {
  let portato: Portato
  let navigators: Navigators
  @Environment(Notifications.self) private var notifications
  @Environment(\.scenePhase) private var phase

  private struct Look: Equatable {
    var hosts: [String]
    var shown: Notifications.Subject?
    var stateAt: Date?
    var personalAt: Date?
    var isActive: Bool
  }

  private var look: Look {
    let session = portato.session
    return Look(
      hosts: portato.vault.hosts.map(\.id),
      shown: session.flatMap { session in
        navigators.of(session).subject.map { Notifications.Subject(host: session.id, id: $0) }
      },
      stateAt: session?.stateAt, personalAt: session?.personal.stateAt, isActive: phase == .active)
  }

  func body(content: Content) -> some View {
    content
      .onChange(of: look.shown, initial: true) { _, shown in notifications.shown = shown }
      .onChange(of: notifications.tapped, initial: true) { _, tapped in
        guard let tapped else { return }
        notifications.tapped = nil
        follow(tapped)
      }
      .task { await portato.push.begin() }
      .task(id: look) {
        guard look.isActive else { return }
        // The state of a computer that works changes many times in a second.
        try? await Task.sleep(for: .milliseconds(300))
        if !Task.isCancelled { await notifications.clean(hosts: look.hosts, session: portato.session) }
      }
  }

  private func follow(_ notice: PushNotice) {
    guard let host = portato.vault.hosts.first(where: { $0.id == notice.host }) else { return }
    portato.open(host)
    guard let session = portato.session, session.id == host.id else { return }
    navigators.of(session).go(to: notice)
    if notice.subject == PushNotice.images { session.images.open(nil) }
  }
}
