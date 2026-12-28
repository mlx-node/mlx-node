import LegatoDesk
import LegatoKit
import SwiftUI

/// What keeps Legato from a text, and what helps.
struct NoticeCard: View {
  let model: PanelModel
  let notice: PanelNotice
  @Environment(DeskModel.self) private var app

  var body: some View {
    VStack(alignment: .leading, spacing: 12) {
      switch notice {
      case .selection(.noAccess(let source)): NoAccess(source: source)
      case .selection(.excluded(let source)):
        PanelProblem(title: "Legato is off in \(source.name)", advice: "You switched it off there.", tone: .warning)
        Button("Switch it on again") {
          app.settings.mac.excludedApps.removeAll { $0.id == source.bundleId }
          model.onReadAgain()
        }
        .buttonStyle(.portato(.secondary, wide: false, scales: true))
      case .selection(.secure):
        PanelProblem(
          title: "Legato does not read passwords",
          advice: """
            The keyboard is in a password field, or an app keeps its keys secret, as Terminal does with Secure \
            Keyboard Entry.
            """, tone: .warning)
      case .selection(.nothingSelected): EmptyView()
      case .selection(.tooLong):
        PanelProblem(
          title: "The text is too long",
          advice: "Legato takes up to \(Formats.count(DeskLimits.characters)) characters at once. Select a part of it.",
          tone: .warning)
      case .selection(.noAnswer(let source)):
        PanelProblem(
          title: "\(source?.name ?? "This app") does not say what is selected",
          advice: "The text can still come to Legato in another way.", tone: .warning)
        OtherWays(title: "Other ways")
      case .selection(.clipboardNotSaved):
        PanelProblem(
          title: "Legato cannot take this text now",
          advice: SelectionProblem.clipboardWords + " Copy something else and try again.", tone: .warning)
      case .picture(.noAccess): NoScreen()
      case .picture(.noText):
        PanelProblem(title: "No text found", advice: "Take a larger part, or a sharper picture.", tone: .warning)
        Button("Read text from the screen", action: model.onReadScreen)
          .buttonStyle(.portato(.secondary, wide: false, scales: true))
      case .picture(.notAPicture), .file:
        PanelProblem(
          title: "Legato cannot read this file", advice: "Drop a picture, a text file or a Word document.",
          tone: .warning)
      case .picture(.failed): PanelProblem(title: "The picture could not be read", advice: "Try it again.")
      }
    }
    .padding(12)
    .frame(maxWidth: .infinity, alignment: .leading)
    .card()
  }
}

private struct NoAccess: View {
  let source: SourceApp?
  @Environment(DeskModel.self) private var app
  @State private var isAllowed = false

  var body: some View {
    let name = source?.name ?? "this app"
    let access = app.desk.access
    if isAllowed {
      PanelProblem(
        title: "Legato may read \(name) now",
        advice: "Select the text again\(shortcut.map { ", and press \($0)" } ?? "").",
        tone: .success)
    } else {
      PanelProblem(
        title: "Legato may not read \(name)",
        advice: access.hasAppList
          ? "Allow \(name) for Legato. Then the pill, the shortcut and Replace work there."
          : "In System Settings, open Privacy & Security, then Accessibility, and switch on Legato.",
        tone: .warning)
      HStack(spacing: 8) {
        if access.hasAppList, let source {
          Button("Allow \(source.name)") { access.askForControl(of: source.bundleId) }
            .buttonStyle(.portato(wide: false, scales: true))
          Button("Open System Settings", action: access.askForControl)
            .buttonStyle(.portato(.secondary, wide: false, scales: true))
        } else {
          Button("Open System Settings", action: access.askForControl).buttonStyle(.portato(wide: false, scales: true))
        }
      }
      OtherWays(title: "This works without it")
        // Only while this is on the screen, because each question can put Legato into a list of the system.
        .task {
          while !Task.isCancelled {
            isAllowed = source.map { access.mayControl($0.bundleId) } ?? (access.control != .none)
            if isAllowed { return }
            try? await Task.sleep(for: .seconds(1))
          }
        }
    }
  }

  private var shortcut: String? { app.settings.mac.shortcuts.open?.words }
}

/// What works when Legato cannot read a selection.
private struct OtherWays: View {
  let title: String
  @Environment(DeskModel.self) private var app

  var body: some View {
    @Bindable var app = app
    VStack(alignment: .leading, spacing: 0) {
      Text(title).font(.ui(.footnote, .medium)).foregroundStyle(Theme.secondary)
        .accessibilityAddTraits(.isHeader)
        .padding(.bottom, 6)
      if let shortcut = app.settings.mac.shortcuts.open?.words {
        way("doc.on.doc", "Copy the text with ⌘C, then press \(shortcut)")
      }
      way("contextualmenu.and.cursorarrow", "Pick Open in Legato in the Services menu of the app")
      Toggle(isOn: $app.settings.mac.opensOnDoubleCopy) { way("command", "Press ⌘C twice") }.toggleStyle(.desk)
    }
    .padding(12)
    .well()
  }

  private func way(_ symbol: String, _ text: String) -> some View {
    HStack(alignment: .firstTextBaseline, spacing: 10) {
      Image(systemName: symbol).foregroundStyle(Theme.secondary).frame(width: 18).accessibilityHidden(true)
      Text(text).fixedSize(horizontal: false, vertical: true)
    }
    .font(.ui(.callout))
    .frame(minHeight: Theme.reach)
  }
}

private struct NoScreen: View {
  @Environment(DeskModel.self) private var app

  var body: some View {
    PanelProblem(
      title: "Legato may not see the screen",
      advice: """
        In System Settings, open Privacy & Security, then Screen & System Audio Recording, and switch on Legato. After \
        that, restart Legato.
        """, tone: .warning)
    HStack(spacing: 8) {
      Button("Open System Settings", action: app.desk.access.openScreenSettings)
        .buttonStyle(.portato(wide: false, scales: true))
      Button("Restart Legato") { Relaunch.now(app) }.buttonStyle(.portato(.secondary, wide: false, scales: true))
    }
    Text("Without it, you can drop or paste a picture here.").font(.ui(.callout)).foregroundStyle(Theme.secondary)
  }
}
