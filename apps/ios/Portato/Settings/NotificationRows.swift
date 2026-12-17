import PortatoKit
import SwiftUI

/// What this device wants to hear about, and why it does not hear it.
struct NotificationRows: View {
  @Bindable var push: PushRegistration
  let hosts: [SavedHost]
  @Environment(\.openURL) private var openURL

  private var isOn: Bool { push.needsPerson || push.finished }

  var body: some View {
    VStack(alignment: .leading, spacing: 0) {
      row("When Portato needs you", "An approval, a question or a plan waits for you.", isOn: $push.needsPerson)
      Divider().overlay(Theme.border)
      row("When work is finished", "An answer or a picture is ready.", isOn: $push.finished)
      if isOn { problems }
    }
    .motion(Motion.smooth, value: isOn)
    .motion(Motion.smooth, value: push.permission)
    .motion(Motion.smooth, value: push.isServiceDown)
  }

  private func row(_ title: String, _ detail: String, isOn: Binding<Bool>) -> some View {
    Toggle(isOn: isOn) {
      VStack(alignment: .leading, spacing: 2) {
        Text(title)
        Text(detail).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
      }
    }
    .tint(Theme.success)
    .settingsRow()
  }

  @ViewBuilder private var problems: some View {
    if push.permission == .denied {
      problem("Notifications are off for Portato in the \(UIDevice.current.model)'s Settings.") {
        Button("Open Settings") {
          if let url = URL(string: UIApplication.openNotificationSettingsURLString) { openURL(url) }
        }
        .buttonStyle(.portato(.secondary))
      }
    } else {
      if push.isServiceDown {
        problem("Portato's push service does not answer. The app tries again at its next start.")
      }
      ForEach(hosts.filter { push.isTooOld($0.id) }) { host in
        problem("Update Portato on \(host.name) to get its notifications.")
      }
      ForEach(hosts.filter { push.hasNoKeychain($0.id) }) { host in
        problem("\(host.name) cannot send notifications, because it cannot use its system keychain.")
      }
      ForEach(hosts.filter { push.hasOldSwitches($0.id) }) { host in
        problem("\(host.name) is away and still uses your last choice. To stop its notifications now, turn both off.")
      }
    }
  }

  private func problem(_ text: String, @ViewBuilder end: () -> some View = { EmptyView() }) -> some View {
    VStack(alignment: .leading, spacing: 12) {
      ProblemLine(text: text, tone: .warning)
      end()
    }
    .padding(16)
    .background(Tone.warning.fill, in: .rect)
    .transition(.opacity)
  }
}
