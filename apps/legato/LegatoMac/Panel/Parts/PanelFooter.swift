import LegatoDesk
import LegatoKit
import SwiftUI

/// What came of Replace, and the buttons of the panel.
struct PanelFooter: View {
  let model: PanelModel
  /// The pointer is on a button that works on the answer, so it must not move.
  @Binding var isOver: Bool

  private static let advice = "Copy something else, and open the text again."

  var body: some View {
    VStack(alignment: .leading, spacing: 8) {
      if let outcome = model.outcome {
        let words = outcome.words(in: model.work?.origin.app?.name)
        HintLine(text: words.text, tone: words.tone).padding(.horizontal, 4).transition(.opacity)
      } else if model.lacksClipboard {
        HintLine(text: "There is no Replace for this text now. \(SelectionProblem.clipboardWords) \(Self.advice)")
          .padding(.horizontal, 4)
      }
      HStack(spacing: 8) {
        if model.work?.question.choice != .check { CompareButton(model: model) }
        Spacer(minLength: 0)
        HStack(spacing: 8) {
          CopyWord(model: model, kind: model.hasPlace ? .secondary : .primary)
          if model.hasPlace {
            Button("Replace", action: model.replace)
              .buttonStyle(.portato(wide: false, scales: true))
              .disabled(model.replacement == nil)
              .help("Put the answer in the place of your text", keys: "⌘R")
          }
        }
        .onHover { isOver = $0 }
      }
    }
    .motion(Motion.standard, value: model.outcome)
  }
}

/// Copy turns into a check mark and back. Its width stays.
private struct CopyWord: View {
  let model: PanelModel
  let kind: PortatoButtonStyle.Kind

  var body: some View {
    let isCopied = model.copied == PanelAnswer.mainId
    Button(action: model.copy) {
      ZStack {
        Text("Copy").opacity(isCopied ? 0 : 1)
        Image(systemName: "checkmark").opacity(isCopied ? 1 : 0).scaleEffect(isCopied ? 1 : 0.7)
      }
    }
    .buttonStyle(.portato(kind, wide: false, scales: true))
    .disabled(model.copyable == nil)
    .motion(Motion.snappy, value: isCopied)
    .help("Copy the answer", keys: "⌘C")
    .accessibilityLabel(isCopied ? "Copied" : "Copy")
  }
}

/// Asks the other models that the person picked about this text, or none.
private struct CompareButton: View {
  let model: PanelModel
  @Environment(DeskModel.self) private var app

  var body: some View {
    let isOn = model.compares && !model.compared.isEmpty
    // Copy and Replace wait too: the changed text has no answer yet.
    let waits = model.isChanged && !model.compared.isEmpty
    Button {
      if model.compared.isEmpty { app.showSettings(.compare) } else { model.toggleCompare() }
    } label: {
      HStack(spacing: 6) {
        Image(systemName: "rectangle.split.2x1").foregroundStyle(isOn ? Theme.foreground : Theme.secondary)
        Text("Compare").foregroundStyle(isOn ? Theme.foreground : Theme.secondary)
      }
      .font(.ui(.callout, .medium))
      .padding(.horizontal, 10)
      .frame(minHeight: 30)
      .background(isOn ? Theme.picked : .clear, in: .rect(cornerRadius: Theme.controlRadius, style: .continuous))
      .contentShape(.rect)
    }
    .buttonStyle(.row)
    .disabled(waits)
    .opacity(waits ? 0.4 : 1)
    .motion(Motion.fast, value: isOn)
    .help(isOn ? "Ask only the first model" : "Ask other models about this text too")
    .accessibilityAddTraits(isOn ? .isSelected : [])
  }
}

/// The answers of the other models, under the first one.
struct ComparedAnswers: View {
  let model: PanelModel
  @Environment(DeskModel.self) private var app

  var body: some View {
    if model.compares, let answers = model.work?.answers, answers.check == nil, !answers.others.isEmpty {
      VStack(alignment: .leading, spacing: 8) {
        ForEach(answers.others) { AnswerBox(model: model, answer: $0) }
        Button("Choose the models") { app.showSettings(.compare) }
          .buttonStyle(.row)
          .font(.ui(.footnote, .medium))
          .foregroundStyle(Theme.secondary)
          .padding(.horizontal, 6)
          .frame(minHeight: Theme.reach)
      }
      .transition(.opacity)
    }
  }
}
