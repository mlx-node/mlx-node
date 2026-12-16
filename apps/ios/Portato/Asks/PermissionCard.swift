import PortatoKit
import SwiftUI

/// A command, an edit or a tool call that waits for an OK.
struct PermissionCard: View {
  let ask: AskContext
  let request: PermissionAsk

  private enum Step { case main, note, never }
  @State private var step = Step.main
  @State private var note = ""
  @State private var isExact = false
  @State private var arm = CardArm()
  @FocusState private var isWriting: Bool

  init(ask: AskContext, body: PermissionAsk) {
    self.ask = ask
    request = body
  }

  var body: some View {
    AskCard(icon: request.access.icon, title: request.access.title, ask: ask) {
      if step == .main, request.deny != nil { more }
    } content: {
      switch step {
      case .main: main
      case .note: noteStep
      case .never: neverStep
      }
    } buttons: {
      switch step {
      case .main: mainButtons
      case .note:
        AskButtons {
          Button("Back") { step = .main }.buttonStyle(.portato(.secondary))
          AsyncButton("Deny and send") {
            _ = await ask.send(
              .deny(note: note.trimmingCharacters(in: .whitespacesAndNewlines)), "Denied · note sent", .neutral)
          }
          .buttonStyle(.portato(.dangerFill))
          .disabled(note.allSatisfy(\.isWhitespace))
        }
      case .never:
        AskButtons {
          Button("Back") { step = .main }.buttonStyle(.portato(.secondary))
          AsyncButton("Never allow") { _ = await ask.send(.neverAllow(exact: isExact), "Never allowed", .neutral) }
            .buttonStyle(.portato(.dangerFill))
        }
      }
    }
    .motion(Motion.smooth, value: step)
  }

  @ViewBuilder private var main: some View {
    if let about = request.about { AskNote(about) }
    well
    if let reason = request.reason(ask.mode, folder: ask.folder, temp: ask.temp) {
      HStack(alignment: .firstTextBaseline, spacing: 8) {
        Image(systemName: ask.mode == .bypass ? "shield.slash" : "checkmark.shield")
          .foregroundStyle(ask.mode == .bypass ? Theme.danger : Theme.secondary).accessibilityHidden(true)
        Text(reason)
      }
      .font(.ui(.footnote))
    }
    ForEach(request.warnings, id: \.self) { ProblemLine(text: $0, tone: .warning) }
    ForEach(request.notes(ask.mode, ofRun: ask.interaction.fromRun != nil), id: \.self) { AskNote($0) }
  }

  @ViewBuilder private var well: some View {
    if request.access == .bash, let command = request.command {
      AskWell(title: "Command", text: command)
    } else if request.access == .edit, let path = request.path {
      AskWell(title: "File", text: path)
      if let real = request.resolvedPath { AskWell(title: "Writes to (a link on disk leads here)", text: real) }
      if !request.input.isEmpty { AskWell(title: "Input", text: request.input) }
    } else {
      AskWell(title: "Input", text: request.input)
    }
  }

  @ViewBuilder private var mainButtons: some View {
    AskButtons {
      if let deny = request.deny {
        AsyncButton(deny.label) { _ = await ask.send(.option(deny.option.id), "Denied", .neutral) }
          .buttonStyle(.portato(.secondary))
      }
      if let once = request.once {
        AsyncButton(once.label) { await allow(once, "Allowed once") }.buttonStyle(.portato())
      }
    }
    if let always = request.always(ask.mode) {
      AsyncButton(always.label) {
        await allow(always, request.access == .edit ? "All edits allowed" : "Always allowed")
      }
      .buttonStyle(.portato(.secondary))
    }
  }

  private func allow(_ choice: PermissionAsk.Choice, _ receipt: String) async {
    guard arm.isReady else { return }
    _ = await ask.send(.option(choice.option.id), receipt, .success)
  }

  private var more: some View {
    Menu {
      Button(
        ask.interaction.from.map { "Deny and tell \(PlainText.oneLine($0)) why…" } ?? "Deny and say why…",
        systemImage: "text.bubble"
      ) {
        step = .note
        isWriting = true
      }
      if request.access == .bash, let short = request.neverShort {
        Button("Never allow \(PlainText.oneLine(short))…", systemImage: "hand.raised", role: .destructive) {
          step = .never
        }
      }
    } label: {
      Image(systemName: "ellipsis").foregroundStyle(Theme.secondary).frame(width: 44, height: 28).contentShape(.rect)
    }
    .accessibilityLabel("More ways to deny")
    .padding(.trailing, -10)
  }

  @ViewBuilder private var noteStep: some View {
    TextField("What should it do instead?", text: $note, axis: .vertical)
      .lineLimit(2...6)
      .padding(.vertical, 10)
      .field()
      .focused($isWriting)
      .onChange(of: note) { if note.count > 4_000 { note = String(note.prefix(4_000)) } }
    AskNote(
      request.access == .bash
        ? "The command will not run. The agent reads your note and goes on."
        : "This will not happen. The agent reads your note and goes on.")
  }

  @ViewBuilder private var neverStep: some View {
    let short = request.neverShort ?? ""
    let exact = request.neverExact ?? short
    Text("Never allow, in this folder, commands that start with:").font(.ui(.subheadline))
    VStack(spacing: 0) {
      ChoiceRow(title: PlainText.oneLine(short), isPicked: !isExact) { isExact = false }
      if exact != short {
        Divider().overlay(Theme.border)
        ChoiceRow(title: PlainText.oneLine(exact), isPicked: isExact) { isExact = true }
      }
    }
    .card(radius: Theme.wellRadius)
    AskNote(
      """
      The app denies these by itself, in every mode. The agent is told and goes on. You can remove the rule from the \
      permission menu on \(ask.hostName).
      """
    )
  }
}
