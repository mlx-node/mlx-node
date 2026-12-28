import LegatoDesk
import LegatoKit
import SwiftUI

/// The text that the answer is about: one line of it, or a field to change it.
struct SourceBox: View {
  let model: PanelModel

  var body: some View {
    VStack(alignment: .leading, spacing: 0) {
      if model.isTextOpen { OpenSource(model: model) } else { FoldedSource(model: model) }
    }
    .motion(Motion.smooth, value: model.isTextOpen)
  }
}

private struct FoldedSource: View {
  let model: PanelModel

  var body: some View {
    let line = PlainText.wordsLine(String(model.text.prefix(400)))
    let isRight = model.detected.map { Locale.Language(identifier: $0).characterDirection == .rightToLeft } == true
    HStack(spacing: 2) {
      Button { model.isTextOpen = true } label: {
        Text(line)
          .lineLimit(1)
          .foregroundStyle(Theme.secondary)
          .frame(maxWidth: .infinity, alignment: isRight ? .trailing : .leading)
          .padding(.horizontal, 8)
          .frame(minHeight: Theme.reach)
          .contentShape(.rect)
      }
      .buttonStyle(.row)
      .help("Change the text")
      .accessibilityLabel("Your text")
      .accessibilityValue(model.text)
      .accessibilityHint("Opens it to change it")
      SpeakIcon(model: model, id: PanelModel.sourceId, speak: model.speakText)
    }
    .transition(.opacity)
  }
}

private struct OpenSource: View {
  @Bindable var model: PanelModel

  /// What the field is for, while it is empty.
  static let prompt = "Type or paste a text, or drop a picture"

  var body: some View {
    VStack(alignment: .leading, spacing: 4) {
      SourceEditor(
        text: $model.text, prompt: Self.prompt, size: model.textSize, most: 180, start: { model.start() },
        take: { board in
          if case .text? = GivenText(board) { return false }
          return model.take(board)
        }
      )
      .padding(.horizontal, 12)
      .padding(.top, 10)
      if model.isTooLong {
        HintLine(
          text: """
            \(Formats.count(model.text.count)) characters. Legato takes up to \(Formats.count(DeskLimits.characters)) \
            at once.
            """
        )
        .padding(.horizontal, 12)
      }
      HStack(spacing: 2) {
        if model.isBlank {
          PanelIcon("Text from the screen", icon: "text.viewfinder", act: model.onReadScreen)
        } else {
          SpeakIcon(model: model, id: PanelModel.sourceId, speak: model.speakText)
          PanelIcon("Empty the field", icon: "xmark.circle", act: model.forgetText)
          if model.work != nil {
            PanelIcon("Show one line", icon: "chevron.up") { model.isTextOpen = false }
          }
        }
        Spacer(minLength: 0)
        StartButton(isOn: model.canStart, isNew: model.isChanged || model.work == nil) {
          model.start(isNew: !model.isChanged)
        }
      }
      .padding(.horizontal, 6)
      .padding(.bottom, 5)
    }
    .card(radius: Theme.panelRadius)
    .transition(.opacity)
  }
}

/// Dark while the text waits for its answer.
private struct StartButton: View {
  let isOn: Bool
  let isNew: Bool
  let start: () -> Void

  var body: some View {
    let isDark = isOn && isNew
    Button(action: start) {
      Image(systemName: "arrow.up").font(.ui(.footnote, .bold))
        .foregroundStyle(isDark ? Theme.background : isOn ? Theme.secondary : Theme.tertiary)
        .frame(width: 24, height: 24)
        .background(isDark ? Theme.foreground : Theme.foreground.opacity(0.08), in: .circle)
        .frame(width: Theme.reach, height: Theme.reach)
        .contentShape(.rect)
    }
    .buttonStyle(.press)
    .disabled(!isOn)
    .motion(Motion.fast, value: isDark)
    .help("Start", keys: "↩")
    .accessibilityLabel("Start")
  }
}
