import PortatoPush
import UserNotifications

/// Puts the computer's own words in the place of the generic ones of a push.
final class NotificationService: UNNotificationServiceExtension {
  private var deliver: ((UNNotificationContent) -> Void)?
  private var content = UNNotificationContent()

  override func didReceive(
    _ request: UNNotificationRequest, withContentHandler deliver: @escaping (UNNotificationContent) -> Void
  ) {
    (self.deliver, content) = (deliver, request.content)
    content = PushNotice.fill(request.content, keys: PushKeychain().all())
    finish()
  }

  override func serviceExtensionTimeWillExpire() { finish() }

  private func finish() {
    deliver?(content)
    deliver = nil
  }
}
