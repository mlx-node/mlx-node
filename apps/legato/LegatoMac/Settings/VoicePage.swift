import AVFoundation
import LegatoDesk
import LegatoKit
import SwiftUI

struct VoicePage: View {
  @Environment(DeskModel.self) private var app

  var body: some View {
    @Bindable var app = app
    SettingsPageBody(intro: "Legato reads a text or an answer aloud when you click the speaker.") {
      RowGroup {
        SourceRow(source: .system)
        RowLine()
        SourceRow(source: .gemini)
        RowLine()
        SettingRow(title: "Speed") {
          Segments(
            title: "Speed", choices: VoiceSettings.Speed.allCases.map { ($0, $0.name) },
            picked: $app.settings.mac.voice.speed)
        }
      }
      if app.settings.mac.voice.source == .gemini {
        NaturalVoices().transition(.opacity)
      } else {
        MacVoices().transition(.opacity)
      }
    }
    .motion(Motion.smooth, value: app.settings.mac.voice.source)
    .onDisappear { app.desk.voice.stop() }
  }
}

nonisolated extension VoiceSettings.Speed {
  var name: String {
    switch self {
    case .slow: "Slow"
    case .normal: "Normal"
    case .fast: "Fast"
    case .faster: "Faster"
    }
  }
}

private struct SourceRow: View {
  let source: VoiceSettings.Source
  @Environment(DeskModel.self) private var app

  var body: some View {
    ChoiceRow(
      title: source == .system ? "Voices of this Mac" : "Natural voices of Google",
      detail: source == .system
        ? "Free, and nothing leaves this Mac."
        : "They sound like a person. Google gets each text that you hear, with your Gemini key.",
      isPicked: app.settings.mac.voice.source == source, presses: true
    ) {
      app.desk.voice.stop()
      app.settings.mac.voice.source = source
    }
  }
}

/// Plays one sentence with the voice of its row.
private struct SampleButton: View {
  let name: String
  let text: String
  let language: String
  let source: VoiceSettings.Source
  @Environment(DeskModel.self) private var app

  var body: some View {
    let voice = app.desk.voice
    let id = "sample-\(source.rawValue)-\(language)"
    let isSpeaking = voice.speaking == id
    Button {
      voice.speak(text, language: language, id: id, by: source)
    } label: {
      LegatoIcon(isSpeaking ? "stop.fill" : "play.fill", size: 14)
        .foregroundStyle(isSpeaking ? Theme.foreground : Theme.secondary)
        .opacity(isSpeaking && voice.isWaiting ? 0 : 1)
        .overlay { if isSpeaking, voice.isWaiting { Spinner() } }
        .frame(width: Theme.reach, height: Theme.reach)
        .contentShape(.rect)
    }
    .buttonStyle(.row)
    .accessibilityLabel(isSpeaking ? "Stop" : "Hear \(name)")
  }
}

/// A problem that belongs to the voices of `source`: the panel can have left one of the others.
private struct VoiceProblemLine: View {
  let source: VoiceSettings.Source
  @Environment(DeskModel.self) private var app

  var body: some View {
    switch (app.desk.voice.problem, source) {
    case (.noVoice(let tag), .system):
      ProblemLine(
        text: "This Mac has no voice for \(Languages.englishName(tag)). You can add one, as the steps below say.",
        tone: .warning)
    case (.model(.notSetUp), .gemini): ProblemLine(text: "The natural voice needs a Gemini key.", tone: .warning)
    case (.model(let problem), .gemini): ProblemLine(text: "\(problem.title). \(problem.advice)", tone: .warning)
    default: EmptyView()
    }
  }
}

// MARK: Mac

private struct MacVoices: View {
  @Environment(DeskModel.self) private var app
  /// Languages that the person added on this page.
  @State private var more: [String] = []
  /// The list of the system is read again when a voice was added there.
  @State private var turn = 0
  @State private var choices: [String: SystemVoices.Choice] = [:]

  var body: some View {
    let languages = app.settings.voiceLanguages(more: more, device: Locale.preferredLanguages)
    RowGroup("Voice of each language") {
      ForEach(languages, id: \.self) { language in
        if language != languages.first { RowLine() }
        MacVoiceRow(language: language, choice: choices[language])
      }
      RowLine()
      SettingRow(title: "Another language") {
        SelectField(title: "Another language", value: "Add a language", search: "Find a language") {
          [
            MenuGroup(
              Self.all.filter { !languages.contains($0.key) }.map { choice in
                MenuRow.language(choice.key, choice.name, isPicked: false) { more.append(choice.key) }
              })
          ]
        }
      }
    } note: {
      VoiceProblemLine(source: .system)
    }
    .motion(Motion.smooth, value: languages)
    .onReceive(NotificationCenter.default.publisher(for: AVSpeechSynthesizer.availableVoicesDidChangeNotification)) {
      _ in
      turn += 1
      // The voice that was missing can be there now. The system also sends this a moment after a voice begins to speak.
      if app.desk.voice.speaking == nil { app.desk.voice.stop() }
    }
    .task(id: Question(languages: languages, turn: turn)) {
      let found = await SystemVoices.choices(for: languages)
      if !Task.isCancelled { choices = found }
    }
    BetterVoices()
  }

  private struct Question: Equatable {
    var languages: [String]
    var turn: Int
  }

  /// One row for each key: British and American voices are in one list.
  private static let all: [(key: String, name: String)] = {
    var keys: Set<String> = []
    return LanguageChoices.all.map { (SystemVoices.key(for: $0.tag), $0.tag) }
      .filter { keys.insert($0.0).inserted }
      .map { ($0.0, Languages.englishName($0.0)) }
  }()
}

private struct MacVoiceRow: View {
  let language: String
  /// Nil until the system said it.
  let choice: SystemVoices.Choice?
  @Environment(DeskModel.self) private var app

  var body: some View {
    let name = Languages.englishName(language)
    let voices = choice?.voices ?? []
    let picked = voices.first { $0.id == app.settings.mac.voice.systemVoices[language] }
    SettingRow(title: name, detail: choice?.voices.isEmpty == true ? "This Mac has no voice for it yet." : nil) {
      if !voices.isEmpty {
        HStack(spacing: 4) {
          SelectField(
            title: "Voice for \(name)",
            value: picked.map { full($0) } ?? choice?.standard.map { "Automatic, \($0.name)" } ?? "Automatic",
            search: "Find a voice"
          ) {
            [
              MenuGroup([
                MenuRow(id: "", title: "Automatic", note: choice?.standard?.name, isPicked: picked == nil) { pick(nil) }
              ]),
              MenuGroup(
                voices.map { voice in
                  MenuRow(
                    id: voice.id, title: voice.name, note: note(voice), isPicked: voice.id == picked?.id,
                    also: note(voice) ?? ""
                  ) { pick(voice.id) }
                }),
            ]
          }
          SampleButton(name: name, text: VoiceSamples.text(language), language: language, source: .system)
        }
      }
    }
  }

  private func pick(_ id: String?) { app.settings.mac.voice.systemVoices[language] = id }

  private func full(_ voice: SystemVoice) -> String {
    [voice.name, note(voice)].compactMap(\.self).joined(separator: ", ")
  }

  /// Two regions can have a voice with the same name.
  private func note(_ voice: SystemVoice) -> String? {
    let region = Locale.Language(identifier: voice.language).region?.identifier
    let place = region.flatMap { Locale(identifier: "en").localizedString(forRegionCode: $0) }
    let quality: String? =
      switch voice.quality {
      case .premium: "premium"
      case .enhanced: "enhanced"
      case .normal: nil
      }
    let words = [place, quality].compactMap(\.self)
    return words.isEmpty ? nil : words.joined(separator: ", ")
  }
}

private struct BetterVoices: View {
  @Environment(\.openURL) private var openURL

  /// The page that has the voices, by the name that the search of System Settings uses for it.
  private static let page = URL(
    string: "x-apple.systempreferences:com.apple.Accessibility-Settings.extension?AX_FEATURE_SPOKENCONTENT")

  var body: some View {
    RowGroup("Better voices for free") {
      VStack(alignment: .leading, spacing: 10) {
        NumberedStep(
          number: 1, text: "In System Settings, open \(name("Accessibility")), then \(name("Read & Speak")).")
        NumberedStep(number: 2, text: "Click the info button beside \(name("System voice")).")
        NumberedStep(number: 3, text: "Pick a language, and download a voice that says Enhanced or Premium.")
        Button("Open System Settings") { if let page = Self.page { openURL(page) } }
          .buttonStyle(.portato(.secondary, wide: false, scales: true))
          .padding(.top, 2)
      }
      .padding(14)
      .frame(maxWidth: .infinity, alignment: .leading)
    } note: {
      Text("Legato takes a better voice as soon as it is there, unless you picked another one.")
    }
  }

  /// Not with `**`, which is bold.
  private func name(_ words: String) -> Text { Text(words).font(.ui(.subheadline, .medium)) }
}

// MARK: Natural

private struct NaturalVoices: View {
  @Environment(DeskModel.self) private var app
  @State private var isConsentOpen = false

  var body: some View {
    if !app.keys.has(.gemini) {
      HintCard(text: "The natural voices need a Gemini key.") { PageLink(title: "Add a key", page: .model) }
    } else if !app.isAllowed(.gemini) {
      HintCard(text: "Google may not get your texts yet.") {
        Button("Allow") { isConsentOpen = true }.buttonStyle(.portato(.secondary, wide: false, scales: true))
      }
      .sheet(isPresented: $isConsentOpen) {
        // The problem was that it was not allowed.
        ConsentSheet(provider: .gemini) { app.desk.voice.stop() }
      }
    }
    let speaker =
      NaturalVoice.speakers.first { $0.id == app.settings.mac.voice.geminiVoice } ?? NaturalVoice.speakers[0]
    let language = SystemVoices.key(for: app.settings.translateTo ?? Locale.preferredLanguages.first ?? "en")
    RowGroup("Voice for all languages") {
      SettingRow(title: "Voice", detail: "It finds the language of a text by itself.") {
        HStack(spacing: 4) {
          SelectField(title: "Voice", value: "\(speaker.id), \(speaker.detail.lowercased())", search: "Find a voice") {
            [
              MenuGroup(
                NaturalVoice.speakers.map { voice in
                  MenuRow(
                    id: voice.id, title: voice.id, note: voice.detail, isPicked: voice == speaker, also: voice.detail
                  ) { app.settings.mac.voice.geminiVoice = voice.id }
                })
            ]
          }
          SampleButton(name: speaker.id, text: VoiceSamples.text(language), language: language, source: .gemini)
            .disabled(!app.keys.has(.gemini) || !app.isAllowed(.gemini))
        }
      }
    } note: {
      VoiceProblemLine(source: .gemini)
    }
  }
}
