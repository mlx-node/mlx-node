import LegatoDesk
import LegatoKit
import SwiftUI

/// What came of Replace, and the buttons of the panel.
struct PanelFooter: View {
  let model: PanelModel
  /// The pointer is on a button that works on the answer, so it must not move.
  @Binding var isOver: Bool
  /// Whether Replace shows its keys. That makes it wider, so it waits while the pointer is on the buttons: the click
  /// that gives the panel the keys can be on Copy.
  @State private var showsKeys = false
  @Environment(\.panelHasKeys) private var hasKeys

  private static let advice = "Copy something else, and open the text again."

  var body: some View {
    VStack(alignment: .leading, spacing: 0) {
      Hairline()
      Group {
        if let outcome = model.outcome {
          let words = outcome.words(in: model.work?.origin.app?.name)
          HintLine(text: words.text, tone: words.tone).transition(.opacity)
        } else if model.lacksClipboard {
          HintLine(text: "There is no Replace for this text now. \(SelectionProblem.clipboardWords) \(Self.advice)")
        }
      }
      .padding(.horizontal, PanelPart<EmptyView>.edge)
      .padding(.top, 10)
      .padding(.bottom, 2)
      HStack(spacing: 8) {
        if model.work?.question.choice != .check { CompareButton(model: model) }
        Spacer(minLength: 0)
        HStack(spacing: 8) {
          CopyWord(model: model, kind: model.hasPlace ? .secondary : .primary)
          if model.hasPlace {
            Button(action: model.replace) {
              HStack(spacing: 8) {
                Text("Replace")
                if showsKeys { QuietKeys("⌘R").opacity(0.6) }
              }
            }
            .buttonStyle(.portato(wide: false, scales: true))
            .disabled(model.replacement == nil)
            .help("Put the answer in the place of your text", keys: "⌘R")
          }
        }
        .onHover {
          isOver = $0
          if !$0 { showsKeys = hasKeys }
        }
      }
      .padding(8)
    }
    .motion(Motion.standard, value: model.outcome)
    .motion(Motion.fast, value: model.copyable == nil)
    .onChange(of: hasKeys, initial: true) { if !isOver { showsKeys = hasKeys } }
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
        if isCopied {
          LegatoIcon("checkmark", draws: .onAppear)
            .foregroundStyle(kind == .primary ? Theme.background : Theme.success)
            .transition(.asymmetric(insertion: .identity, removal: .opacity))
        }
      }
    }
    .buttonStyle(.portato(kind, wide: false, scales: true))
    .disabled(model.copyable == nil)
    .motion(Motion.fast, value: isCopied)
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
      HStack(spacing: 7) {
        LegatoIcon("rectangle.split.2x1")
        Text("Compare")
      }
      .font(.ui(.callout, .medium))
      .foregroundStyle(isOn ? Theme.foreground : Theme.secondary)
      .padding(.horizontal, 10)
      .frame(minHeight: 32)
    }
    .buttonStyle(.quiet(isOn: isOn))
    .disabled(waits)
    .opacity(waits ? 0.4 : 1)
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
      VStack(alignment: .leading, spacing: 0) {
        ForEach(answers.others) { answer in
          Hairline()
          AnswerBox(model: model, answer: answer)
        }
        Hairline()
        Button { app.showSettings(.compare) } label: {
          Text("Choose the models").font(.ui(.footnote, .medium)).foregroundStyle(Theme.secondary)
            .padding(.horizontal, 10)
            .frame(minHeight: 28)
        }
        .buttonStyle(.quiet())
        .environment(\.controlRadius, 10)
        .padding(.horizontal, 8)
        .padding(.vertical, 5)
      }
      .transition(.opacity)
    }
  }
}
