import LegatoDesk
import LegatoKit
import SwiftUI

extension EnvironmentValues {
  /// The keys come to the panel. A pinned one leaves them with the app under it, and there ⌘R does something else.
  @Entry var panelHasKeys = false
}

extension View {
  /// A help tag that names the keys, while they work.
  func help(_ words: String, keys: String?) -> some View { modifier(KeyHelp(words: words, keys: keys)) }
}

private struct KeyHelp: ViewModifier {
  let words: String
  let keys: String?
  @Environment(\.panelHasKeys) private var hasKeys

  func body(content: Content) -> some View {
    // One view for both: another one in the middle of a click would lose the click that gives the panel the keys.
    content.help(keys.map { hasKeys ? "\(words) (\($0))" : words } ?? words)
  }
}

/// An icon of a ``GlideArea``, with its name in a help tag.
struct PanelIcon<Over: View>: View {
  let name: String
  let icon: String
  let keys: String?
  let part: String
  let tint: Color
  let act: () -> Void
  /// Drawn over the icon.
  let over: Over

  /// `part`: for a button whose name changes.
  init(
    _ name: String, icon: String, keys: String? = nil, part: String? = nil, tint: Color = Theme.secondary,
    act: @escaping () -> Void, @ViewBuilder over: () -> Over = { EmptyView() }
  ) {
    (self.name, self.icon, self.keys, self.part, self.tint) = (name, icon, keys, part ?? name, tint)
    (self.act, self.over) = (act, over())
  }

  var body: some View {
    Button(action: act) {
      LegatoIcon(icon, draws: .onChange).overlay { over }
        .foregroundStyle(tint)
        .frame(width: 30, height: 30)
    }
    .buttonStyle(.glide(part))
    .help(name, keys: keys)
    .accessibilityLabel(name)
  }
}

/// Copies a text and is a check mark for a moment, also after ⌘C.
struct CopyIcon: View {
  let model: PanelModel
  let text: String
  let id: String

  var body: some View {
    let isCopied = model.copied == id
    PanelIcon(
      isCopied ? "Copied" : "Copy", icon: isCopied ? "checkmark" : "square.on.square",
      keys: id == PanelAnswer.mainId ? "⌘C" : nil, part: "copy", tint: isCopied ? Theme.success : Theme.secondary
    ) {
      model.copy(text, id: id)
    }
  }
}

/// Reads a text aloud, and stops.
struct SpeakIcon: View {
  let model: PanelModel
  let id: String
  let speak: () -> Void

  var body: some View {
    let isOn = model.voice.speaking == id
    let waits = isOn && model.voice.isWaiting
    PanelIcon(
      isOn ? "Stop reading" : "Read aloud", icon: isOn ? "stop.fill" : "speaker.wave.2", part: "speak",
      tint: waits ? .clear : isOn ? Theme.foreground : Theme.secondary, act: speak
    ) {
      if waits { ProgressView().controlSize(.mini) }
    }
    .motion(Motion.fast, value: isOn)
  }
}

/// Who got the text.
struct SourceLine: View {
  let source: AnswerSource
  /// False: nobody got it, and the line only names the model.
  var isSent = true

  var body: some View {
    HStack(alignment: .firstTextBaseline, spacing: 6) {
      LegatoIcon(source.symbol, size: 14)
      Text(source.words).multilineTextAlignment(.trailing)
    }
    .font(.ui(.caption))
    .foregroundStyle(Theme.tertiary)
    .fixedSize(horizontal: false, vertical: true)
    .help(isSent ? source.sentence : "")
    .accessibilityElement(children: .ignore)
    .accessibilityLabel(isSent ? "\(source.words). \(source.sentence)." : source.words)
  }
}

extension Tone {
  /// The symbol of a sentence in this tone.
  var mark: String {
    switch self {
    case .success: "checkmark.circle"
    case .danger: "exclamationmark.triangle"
    default: "info.circle"
    }
  }
}

/// One sentence that helps, in its color.
struct HintLine: View {
  let text: String
  var tone = Tone.warning

  var body: some View {
    HStack(alignment: .firstTextBaseline, spacing: 8) {
      LegatoIcon(tone.mark, size: 15).foregroundStyle(tone.color)
      Text(text).foregroundStyle(Theme.foreground).fixedSize(horizontal: false, vertical: true)
      Spacer(minLength: 0)
    }
    .font(.ui(.footnote))
    .accessibilityElement(children: .combine)
  }
}

/// A problem of the voice, under the text that it should read.
struct VoiceHint: View {
  let model: PanelModel
  let id: String
  @Environment(DeskModel.self) private var app

  var body: some View {
    if let problem = model.problem(ofVoice: id) {
      Group {
        if case .model(.needsConsent(let provider)) = problem {
          ConsentCard(
            provider: provider, allowed: model.speakAgain, declineTitle: Self.macVoice, decline: model.speakWithMac)
        } else {
          VStack(alignment: .leading, spacing: 8) {
            HintLine(text: words(problem))
            HStack(spacing: 8) {
              switch problem {
              case .model(let reason):
                if reason == .notSetUp { Button("Add a key") { app.showSettings(.model) } }
                Button(Self.macVoice, action: model.speakWithMac)
              case .noVoice: Button("Voice settings") { app.showSettings(.voice) }
              }
            }
            .buttonStyle(.portato(.secondary, wide: false, scales: true))
          }
        }
      }
      .transition(.opacity)
    }
  }

  private static let macVoice = "Use the Mac voice"

  private func words(_ problem: VoiceProblem) -> String {
    switch problem {
    case .model(.notSetUp): "The natural voice needs a Gemini key."
    case .model(let reason): "\(reason.title). \(reason.advice)"
    case .noVoice(let tag):
      """
      This Mac has no voice for \(Languages.englishName(tag)). Download one in System Settings, under Accessibility, \
      Read & Speak.
      """
    }
  }
}
