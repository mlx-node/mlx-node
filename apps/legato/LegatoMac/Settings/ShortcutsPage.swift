import LegatoDesk
import LegatoKit
import SwiftUI

struct ShortcutsPage: View {
  @Environment(DeskModel.self) private var app
  @State private var recorder = ShortcutRecorder()

  var body: some View {
    @Bindable var app = app
    SettingsPageBody(intro: "They work in every app. To change one, click its keys and press the new ones.") {
      RowGroup {
        ForEach(ShortcutName.allCases, id: \.self) { name in
          if name != ShortcutName.allCases.first { RowLine() }
          ShortcutRow(name: name, recorder: recorder)
        }
      }
      RowGroup("Without a permission") {
        SwitchRow(
          title: "Copy twice", detail: "Press ⌘C two times, and Legato opens with the text that you copied.",
          isOn: $app.settings.mac.opensOnDoubleCopy)
        RowLine()
        SettingRow(
          title: "Services menu",
          detail: "Select text in an app, open its menu, and choose Services, then “Open in Legato”."
        ) { EmptyView() }
      }
      PanelKeys()
    }
    .onDisappear { recorder.stop(app) }
  }
}

struct ShortcutRow: View {
  let name: ShortcutName
  let recorder: ShortcutRecorder
  @Environment(DeskModel.self) private var app

  private var keys: KeyShortcut? { app.settings.mac.shortcuts[name] }
  private var isRecording: Bool { recorder.name == name }
  private var problem: String? {
    if let problem = recorder.problem, problem.name == name { return problem.text }
    return isRecording ? nil : app.shortcutProblems[name]?.words(keys?.words ?? "")
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 0) {
      SettingRow(title: name.title, detail: detail) {
        HStack(spacing: 4) {
          KeysButton(title: name.title, keys: keys, held: recorder.held, isRecording: isRecording) {
            if isRecording { recorder.stop(app) } else { recorder.start(name, app) }
          }
          if keys != nil, !isRecording {
            IconButton("Remove the shortcut", icon: "xmark") { recorder.clear(name, app) }
              .font(.ui(.caption, .medium)).foregroundStyle(Theme.tertiary)
          }
          if keys != Shortcuts.standard(name), !isRecording {
            IconButton("Back to \(Shortcuts.standard(name).words)", icon: "arrow.counterclockwise") {
              recorder.start(name, app)
              recorder.take(Shortcuts.standard(name), app)
            }
            .font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
            .help("Back to \(Shortcuts.standard(name).words)")
          }
        }
      }
      if let problem {
        ProblemLine(text: problem, tone: .warning).padding([.horizontal, .bottom], 14).transition(.opacity)
      }
    }
    .motion(Motion.smooth, value: problem)
    .motion(Motion.fast, value: isRecording)
  }

  private var detail: String {
    switch name {
    case .open: "Without a selection, the panel opens empty."
    case .screenText: "Drag a frame around a text in a picture, a video or a menu."
    }
  }
}

/// The keys of a shortcut as caps. While it records, the ones that are down.
private struct KeysButton: View {
  let title: String
  let keys: KeyShortcut?
  let held: String
  let isRecording: Bool
  let press: () -> Void

  var body: some View {
    Button(action: press) {
      HStack(spacing: 4) {
        if isRecording {
          if held.isEmpty {
            Text("Press the keys").foregroundStyle(Theme.secondary)
          } else {
            ForEach(held.map(String.init), id: \.self) { KeyCap(text: $0) }
          }
        } else if let keys {
          ForEach(keys.caps, id: \.self) { KeyCap(text: $0) }
        } else {
          Text("Set keys").foregroundStyle(Theme.secondary)
        }
      }
      .font(.ui(.footnote, .medium))
      // The order of the keys is the same in every script.
      .environment(\.layoutDirection, .leftToRight)
      .padding(.horizontal, 6)
      .frame(minWidth: 108, minHeight: 32)
      .hoverGround(radius: Theme.controlRadius)
      .card(radius: Theme.controlRadius, border: isRecording ? Theme.foreground : Theme.border)
      .contentShape(.rect)
    }
    .buttonStyle(.plain)
    .accessibilityLabel(title)
    .accessibilityValue(isRecording ? "Press the new keys. Escape stops." : keys?.spoken ?? "No shortcut")
    .accessibilityHint(isRecording ? "" : "Records new keys")
  }
}

struct KeyCap: View {
  let text: String

  var body: some View {
    Text(text)
      .font(.ui(.footnote, .medium))
      .padding(.horizontal, 5)
      .frame(minWidth: 22, minHeight: 22)
      .background(Theme.muted, in: .rect(cornerRadius: 5, style: .continuous))
      .overlay { RoundedRectangle(cornerRadius: 5, style: .continuous).strokeBorder(Theme.border) }
  }
}

/// The keys inside the panel. They are fixed.
private struct PanelKeys: View {
  private static let keys = [
    ("↩", "Start"), ("⇧↩", "A new line in your text"), ("⌘1 to ⌘9", "Another action on the same text"),
    ("⌘C", "Copy the answer, or the marked part of it"), ("⌘R", "Replace the text with the answer"),
    ("⌘T", "Try again"), ("⌘.", "Stop the answer"), ("⌘+, ⌘- and ⌘0", "Larger, smaller and normal text"),
    ("esc", "Close"),
  ]

  var body: some View {
    RowGroup("In the panel") {
      Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 20, verticalSpacing: 10) {
        ForEach(Self.keys, id: \.0) { keys, what in
          GridRow {
            Text(keys).font(.ui(.footnote, .medium)).foregroundStyle(Theme.secondary)
            Text(what).fixedSize(horizontal: false, vertical: true)
          }
          .accessibilityElement(children: .combine)
        }
      }
      .padding(14)
      .frame(maxWidth: .infinity, alignment: .leading)
    }
  }
}
