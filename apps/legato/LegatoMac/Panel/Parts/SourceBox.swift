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
    .padding(.horizontal, 8)
    .padding(.bottom, 6)
  }
}

private struct FoldedSource: View {
  let model: PanelModel
  @Environment(\.layoutDirection) private var direction

  var body: some View {
    let line = PlainText.wordsLine(String(model.text.prefix(400)))
    let isRight = model.detected.map { Locale.Language(identifier: $0).characterDirection == .rightToLeft } == true
    let isAlong = isRight == (direction == .rightToLeft)
    HStack(spacing: 0) {
      Button { model.isTextOpen = true } label: {
        // It is longer than its place, and goes out softly there.
        ZStack { Text(line).lineLimit(1).fixedSize().id(line).transition(.swap) }
          .font(.ui(.callout))
          .foregroundStyle(Theme.secondary)
          .frame(minWidth: 0, maxWidth: .infinity, alignment: isAlong ? .leading : .trailing)
          .mask {
            LinearGradient(
              stops: [.init(color: .black, location: 0.88), .init(color: .clear, location: 1)],
              startPoint: isAlong ? .leading : .trailing, endPoint: isAlong ? .trailing : .leading)
          }
          .padding(.horizontal, 10)
          .frame(minHeight: 30)
      }
      .buttonStyle(.quiet())
      .help("Change the text")
      .accessibilityLabel("Your text")
      .accessibilityValue(model.text)
      .accessibilityHint("Opens it to change it")
      GlideArea(radius: 10) { SpeakIcon(model: model, id: PanelModel.sourceId, speak: model.speakText) }
    }
    .transition(.swap)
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
      .padding(.horizontal, 10)
      .padding(.top, 9)
      if model.isTooLong {
        HintLine(
          text: """
            \(Formats.count(model.text.count)) characters. Legato takes up to \(Formats.count(DeskLimits.characters)) \
            at once.
            """
        )
        .padding(.horizontal, 10)
      }
      HStack(spacing: 0) {
        GlideArea(radius: 10) {
          HStack(spacing: 0) {
            if model.isBlank {
              PanelIcon("Text from the screen", icon: "text.viewfinder", act: model.onReadScreen)
            } else {
              SpeakIcon(model: model, id: PanelModel.sourceId, speak: model.speakText)
              PanelIcon("Empty the field", icon: "xmark.circle", act: model.forgetText)
              if model.work != nil {
                PanelIcon("Show one line", icon: "chevron.up") { model.isTextOpen = false }
              }
            }
          }
        }
        Spacer(minLength: 0)
        StartButton(isOn: model.canStart, isNew: model.isChanged || model.work == nil) {
          model.start(isNew: !model.isChanged)
        }
      }
      .padding(.leading, 2)
      .padding(.trailing, 4)
      .padding(.bottom, 2)
    }
    .background(Theme.raisedWell, in: .rect(cornerRadius: 12, style: .continuous))
    .transition(.swap)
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
      LegatoIcon("arrow.up", size: 15)
        .foregroundStyle(isDark ? Theme.background : isOn ? Theme.secondary : Theme.tertiary)
        .frame(width: 24, height: 24)
        .background(isDark ? Theme.foreground : Theme.hover, in: .circle)
        .frame(width: 30, height: 30)
        .contentShape(.rect)
    }
    .buttonStyle(.press)
    .disabled(!isOn)
    .motion(Motion.fast, value: isDark)
    .help("Start", keys: "↩")
    .accessibilityLabel("Start")
  }
}
