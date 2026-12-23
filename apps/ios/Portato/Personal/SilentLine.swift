import PortatoKit
import SwiftUI

/// Under a reminder: this phone stays silent when it comes. The person can change that here.
struct SilentLine: View {
  let session: HostSession
  @Environment(Portato.self) private var portato
  @Environment(\.openURL) private var openURL

  private var push: PushRegistration { portato.push }
  private var device: String { UIDevice.current.model }

  var body: some View {
    // The demo sends nothing.
    if !session.isDemo, push.permission != .unknown {
      if push.permission == .denied {
        line("Notifications are off for Portato in the \(device)'s Settings. A reminder only shows in the app then.") {
          Button("Open Settings") {
            if let url = URL(string: UIApplication.openNotificationSettingsURLString) { openURL(url) }
          }
        }
      } else if push.tells == .off {
        line("This \(device) does not notify you of reminders.") {
          Button("Turn on notifications") { push.tells = .words }
        }
      }
    }
  }

  private func line(_ text: String, @ViewBuilder button: () -> some View) -> some View {
    VStack(alignment: .leading, spacing: 12) {
      ProblemLine(text: text, tone: .warning)
      button().buttonStyle(.portato(.secondary, wide: false))
    }
    .frame(maxWidth: .infinity, alignment: .leading)
  }
}
