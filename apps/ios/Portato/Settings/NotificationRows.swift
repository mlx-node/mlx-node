import PortatoKit
import SwiftUI

/// What this device wants to hear about, and why it does not hear it.
struct NotificationRows: View {
  @Bindable var push: PushRegistration
  let hosts: [SavedHost]
  @Environment(\.openURL) private var openURL
  @Environment(\.dynamicTypeSize) private var type

  private var isOn: Bool { push.needsPerson || push.finished || push.tells != .off }

  var body: some View {
    VStack(alignment: .leading, spacing: 0) {
      row("When Portato needs you", "An approval, a question or a plan waits for you.", isOn: $push.needsPerson)
      Divider().overlay(Theme.border)
      row("When work is finished", "An answer or a picture is ready.", isOn: $push.finished)
      Divider().overlay(Theme.border)
      tells
      if isOn { problems }
    }
    .motion(Motion.smooth, value: isOn)
    .motion(Motion.smooth, value: push.permission)
    .motion(Motion.smooth, value: push.isServiceDown)
  }

  private func row(_ title: String, _ detail: String, isOn: Binding<Bool>) -> some View {
    Toggle(isOn: isOn) { words(title, detail) }
      .tint(Theme.success)
      .settingsRow()
  }

  private func words(_ title: String, _ detail: String) -> some View {
    VStack(alignment: .leading, spacing: 2) {
      Text(title)
      Text(detail).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
    }
  }

  private var tells: some View {
    let title = "Messages of Personal"
    // A large type has no room for the choice beside the title.
    let layout =
      type.isAccessibilitySize ? AnyLayout(VStackLayout(alignment: .leading)) : AnyLayout(HStackLayout(spacing: 12))
    return layout {
      words(title, push.tells.detail).frame(maxWidth: .infinity, alignment: .leading)
      Picker(title, selection: $push.tells) {
        ForEach(TellWords.allCases, id: \.self) { Text($0.name).tag($0) }
      }
      .pickerStyle(.menu)
      .labelsHidden()
      // The row keeps its height: the menu button has its own space around the text.
      .padding(.vertical, -8)
      .padding(.trailing, type.isAccessibilitySize ? 0 : -12)
      .padding(.leading, type.isAccessibilitySize ? -12 : 0)
    }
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
      ForEach(hosts.filter { push.tells != .off && !push.isTooOld($0.id) && push.knowsTells($0.id) == false }) { host in
        problem("Update Portato on \(host.name) to get messages of Personal from it.")
      }
      ForEach(hosts.filter { push.hasNoKeychain($0.id) }) { host in
        problem("\(host.name) cannot send notifications, because it cannot use its system keychain.")
      }
      ForEach(hosts.filter { push.hasOldSwitches($0.id) }) { host in
        problem("\(host.name) is away and still uses your last choice. To stop its notifications now, turn all of them off.")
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

extension TellWords {
  fileprivate var name: String {
    switch self {
    case .words: "With their words"
    case .fixed: "Without their words"
    case .off: "Off"
    }
  }

  fileprivate var detail: String {
    switch self {
    case .words: "A reminder, a report or a question, as Personal wrote it."
    case .fixed: "Only what kind came, for example: A reminder is due."
    case .off: "They wait in Personal."
    }
  }
}
