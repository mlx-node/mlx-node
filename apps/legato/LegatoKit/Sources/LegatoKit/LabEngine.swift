import Foundation
import PortatoKit
import Synchronization

private final class Heard: Sendable {
  private let text: Mutex<String>
  init(_ text: String) { self.text = Mutex(text) }
  func withLock<Result: Sendable>(_ work: (inout sending String) -> sending Result) -> Result { text.withLock(work) }
}

/// Keeps what a model says, for the lab.
private struct Listening: TextModel {
  var real: any TextModel
  var heard: Heard
  var provider: Provider { real.provider }
  var format: AnswerFormat { real.format }
  var width: Int { real.width }
  func name(for task: Prompt.Task) -> String { real.name(for: task) }
  func models() async throws -> [ModelInfo] { try await real.models() }
  func answer(_ prompt: Prompt) -> AsyncThrowingStream<String, any Error> {
    let pieces = real.answer(prompt)
    return AsyncThrowingStream { sink in
      let task = Task {
        do {
          for try await piece in pieces {
            heard.withLock { $0 += piece }
            sink.yield(piece)
          }
          sink.finish()
        } catch {
          sink.finish(throwing: error)
        }
      }
      sink.onTermination = { _ in task.cancel() }
    }
  }
}

/// The pipeline of the app for `legato-lab`, without a pairing, a Keychain and settings on a disk.
@MainActor
package final class LabEngine {
  package enum Place: Sendable {
    /// An engine that listens at an address. No model: the one that it has loaded.
    case engine(url: String, model: String?)
    case company(Provider, key: String, model: String?)
  }

  /// The last answer as it came, before the guards.
  package var raw: String { heard.withLock { $0 } }
  private let heard: Heard
  private let model: any TextModel
  private var settings = WritingSettings()
  private static let device = ["en-US"]

  package init(_ place: Place) {
    let real: any TextModel
    switch place {
    case .engine(let url, let model):
      real = PortatoModel(
        hostId: "lab", hostName: "The engine", choice: ModelChoice(check: model, rewrite: model),
        transport: WebTransport(base: url), engine: PortatoEngine())
    case .company(let provider, let key, let model):
      let choice = ModelChoice(check: model, rewrite: model)
      real =
        switch provider {
        case .openAI: OpenAIModel(key: key, choice: choice, transport: WebTransport(base: OpenAIModel.address))
        case .gemini: GeminiModel(key: key, choice: choice, transport: WebTransport(base: GeminiModel.address))
        default: ClaudeModel(key: key, choice: choice, transport: WebTransport(base: ClaudeModel.address))
        }
    }
    heard = Heard("")
    model = Listening(real: real, heard: heard)
  }

  /// One text with an empty memory, so that each case is a real request. The last result has everything.
  package func check(_ text: String, level: CheckLevel, english: EnglishVariant, rules own: String, keep: [String])
    async throws -> CheckResult?
  {
    var settings = settings
    settings.level = level
    settings.english = english
    settings.rules = own
    settings.words.keep = keep
    var last: CheckResult?
    heard.withLock { $0 = "" }
    let checker = Checker(spelling: NoSpelling())
    let rules = CheckRules(settings, device: Self.device)
    for try await result in checker.check(text, rules: rules, words: settings.words, model: model, problem: nil) {
      last = result
    }
    return last
  }

  package func run(
    _ action: WritingAction, on text: String, not earlier: [String], translateTo: String?,
    translateBack: String? = nil, explainIn: String? = nil, options: RunOptions = RunOptions()
  ) async throws -> String {
    var settings = settings
    settings.translateTo = translateTo
    settings.translateBack = translateBack
    settings.explainIn = explainIn
    var last = ""
    heard.withLock { $0 = "" }
    let answer = Rewriter.run(
      action, on: text, not: earlier, settings: settings, options: options, model: model, device: Self.device)
    for try await piece in answer { last = piece }
    return last
  }

  package static func language(of text: String) -> String? { Languages.detect(text, device: device) }
  /// The links, code and mentions that an answer must still have.
  package static func fixedParts(of text: String) -> [String] { Fixed.parts(text) }
  package static func isEastAsian(_ character: Character) -> Bool { Script.isEastAsian(character) }

  /// Whether `text` has a letter of a script that `language` is written in.
  package static func isScript(of language: String, in text: String) -> Bool {
    let scripts = [
      "ja": "han", "zh": "han", "ko": "hangul", "ru": "cyrillic", "uk": "cyrillic", "ar": "arabic", "hi": "indic",
    ]
    return Script.families(text).contains(scripts[String(language.prefix(2))] ?? "latin")
  }
}

extension CheckResult {
  /// The text with every edit made, as the app makes them.
  package var corrected: String {
    let text = NSMutableString(string: text)
    for edit in corrections.flatMap(\.edits).reversed() {
      text.replaceCharacters(in: edit.range, with: edit.replacement)
    }
    return text as String
  }
}
