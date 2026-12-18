import PortatoKit
import SwiftUI
import UserNotifications

/// What only a delegate hears: the token for pushes, and a push that starts the app without a window.
final class AppDelegate: NSObject, UIApplicationDelegate {
  let notifications = Notifications()
  /// Made with the first window. A start without one opens no connection.
  private(set) lazy var portato = makePortato()

  private func makePortato() -> Portato {
    #if DEBUG
      if Demo.isOn { return Demo.portato() }
      // `-pushService <url>` takes another push service, for example the one of the dev host.
      let service = UserDefaults.standard.string(forKey: "pushService") ?? PushServiceClient.home
      return Portato(system: notifications, service: PushServiceClient(base: service))
    #else
      return Portato(system: notifications)
    #endif
  }

  func application(
    _ application: UIApplication, didFinishLaunchingWithOptions options: [UIApplication.LaunchOptionsKey: Any]? = nil
  ) -> Bool {
    // Set later, it would miss the tap that starts the app.
    UNUserNotificationCenter.current().delegate = notifications
    UploadFile.removeOldCopies()
    return true
  }

  func application(_ application: UIApplication, didRegisterForRemoteNotificationsWithDeviceToken token: Data) {
    portato.push.take(token: token)
  }

  func application(_ application: UIApplication, didFailToRegisterForRemoteNotificationsWithError error: any Error) {
    portato.push.missToken()
  }

  func application(
    _ application: UIApplication, didReceiveRemoteNotification payload: [AnyHashable: Any]
  ) async -> UIBackgroundFetchResult {
    await notifications.takeBack(payload) ? .newData : .noData
  }
}
