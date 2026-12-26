import LegatoDesk
import LegatoKit
import SwiftUI

/// The real thing on a text of this window, and the keys that work in every app.
struct TryStep: View {
  let openModel: () -> Void
  @Environment(DeskModel.self) private var app
  @Environment(PortatoWatch.self) private var portato
  @State private var recorder = ShortcutRecorder()

  private static let text = """
    Liebe Ines, nimm bitte einen warmen Mantel mit. Auf dem Oberdeck weht ein starker Wind.

    I have wrote to the captain yesterday, but he did not answered yet. We will cross that bridge when we come to it.
    """

  var body: some View {
    @Bindable var app = app
    VStack(alignment: .leading, spacing: 24) {
      SetupTitle(title: "Try it here", text: words)
      VStack(alignment: .leading, spacing: 8) {
        SelectableText(text: Self.text, label: "A text to select") {
          // The text keeps the end of its click for itself, so the recorder does not hear of it.
          recorder.stop(app)
          app.ownSelection = $0
        }
        .padding(16)
        .card()
        if let problem = app.problem(portato) {
          HintCard(text: "\(problem.title). You can select the text, but an answer needs a model.") {
            Button("Pick a model", action: openModel).buttonStyle(.portato(.secondary, wide: false, scales: true))
          }
        }
      }
      RowGroup("From any app") {
        ForEach(ShortcutName.allCases, id: \.self) { name in
          ShortcutRow(name: name, recorder: recorder)
          RowLine()
        }
        SwitchRow(
          title: "Copy twice", detail: "Press ⌘C two times, and Legato opens with the text that you copied.",
          isOn: $app.settings.mac.opensOnDoubleCopy)
      } note: {
        Text("Legato waits in the menu bar. Click its face there to write or paste a text.")
      }
    }
    .onDisappear {
      recorder.stop(app)
      app.ownSelection = nil
    }
  }

  private var words: String {
    let keys = app.settings.mac.shortcuts.open?.words
    if app.settings.mac.showsPill { return "Select a part of this text. The pill comes beside it." }
    return keys.map { "Select a part of this text, and press \($0)." } ?? "Select a part of this text."
  }
}
