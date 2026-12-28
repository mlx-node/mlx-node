import Foundation
import NaturalLanguage

/// Languages by their BCP 47 tag.
public enum Languages {
  /// The language of `text`, or nil when it is too short to tell.
  public static func detect(_ text: String, device: [String] = Locale.preferredLanguages) -> String? {
    var east = 0
    var kana = 0
    var words = 0
    var isInWord = false
    for character in text {
      let isEast = Script.isEastAsian(character)
      let isLetter = character.isLetter && !isEast
      if isEast { east += 1 }
      if Script.isKana(character) { kana += 1 }
      if isLetter, !isInWord { words += 1 }
      isInWord = isLetter || (isInWord && character == "'")
    }
    guard east + words > 0 else { return nil }
    let letters = text.count(where: \.isLetter)
    // One Chinese character says about as much as one English word. A text with both is Chinese or Japanese with
    // foreign words in it, and the recognizer calls it English.
    if east > 0, east >= words {
      if kana * 10 >= east { return "ja" }
      let own = String(text.filter { !$0.isLetter || Script.isEastAsian($0) })
      // Many short texts are the same in both scripts, and the recognizer guesses then.
      let isBoth = ["Hant-Hans", "Hans-Hant"].allSatisfy {
        own.applyingTransform(StringTransform($0), reverse: false) == own
      }
      if isBoth { return device.map(base).first { $0.hasPrefix("zh") } ?? "zh-Hans" }
      return recognize(own, hints: [:]).map { $0.tag.hasPrefix("zh") ? $0.tag : "zh-Hans" } ?? "zh-Hans"
    }
    let isShort = letters < 40
    if let best = recognize(text, hints: [:]), best.sure > (isShort ? 0.7 : 0.4) { return best.tag }
    guard isShort else { return nil }
    // Only for a text that says too little by itself: with hints, the recognizer knows no other language, and calls
    // "Bis morgen!" English on an English phone.
    var hints: [NLLanguage: Double] = [:]
    for tag in device { hints[NLLanguage(rawValue: base(tag))] = 0.4 }
    guard !hints.isEmpty, let best = recognize(text, hints: hints), best.sure > 0.6 else { return nil }
    return best.tag
  }

  /// Chinese or Japanese text with words of another language between it, as people write at work.
  static func isMixed(_ text: String) -> Bool {
    guard text.contains(where: Script.isEastAsian) else { return false }
    var words = 0
    var isInWord = false
    for character in text {
      let isLatin = Script.family(character) == "latin"
      if isLatin, !isInWord { words += 1 }
      isInWord = isLatin
    }
    return words >= 2
  }

  /// The name in English, for a prompt: "Chinese (Simplified)", "Portuguese (Brazil)".
  public static func englishName(_ tag: String) -> String {
    let english = Locale(identifier: "en")
    let language = Locale.Language(identifier: tag)
    guard let code = language.languageCode?.identifier, let name = english.localizedString(forLanguageCode: code) else {
      return tag
    }
    if code == "zh" {
      return (language.script ?? Locale.Language(identifier: language.maximalIdentifier).script)?.identifier == "Hant"
        ? "Chinese (Traditional)" : "Chinese (Simplified)"
    }
    guard let region = language.region?.identifier, let place = english.localizedString(forRegionCode: region) else {
      return name
    }
    return "\(name) (\(place))"
  }

  /// Where Translate goes with `text`: the picked language, or the way back when the text is in it already. `from` is
  /// the language of the text when the person picked it. `turnsBack` nil: as the settings of this device say.
  public static func target(
    for text: String, from: String? = nil, settings: WritingSettings, device: [String] = Locale.preferredLanguages,
    turnsBack: Bool? = nil
  ) -> String {
    let to = first(settings, device: device)
    guard turnsBack ?? settings.turnsTranslationsBack, isInFirst(text, from: from, settings: settings, device: device)
    else { return to }
    if let back = settings.translateBack, !isSame(back, to) { return back }
    if let other = device.first(where: { !isSame($0, to) }) { return other }
    return isSame(to, "en") ? "es" : "en"
  }

  /// The text goes the way back.
  public static func isInFirst(
    _ text: String, from: String? = nil, settings: WritingSettings, device: [String] = Locale.preferredLanguages
  ) -> Bool {
    (from ?? detect(text, device: device)).map { isSame($0, first(settings, device: device)) } ?? false
  }

  /// Saves the language that the person picked in Translate for a text. `isBack`: the text is in the first language.
  /// Another form of that one is not saved, because all texts in it would then have no way back.
  public static func save(
    _ tag: String, isBack: Bool, in settings: inout WritingSettings, device: [String] = Locale.preferredLanguages
  ) {
    if !isBack { settings.translateTo = tag }
    if isBack, !isSame(tag, first(settings, device: device)) { settings.translateBack = tag }
  }

  private static func first(_ settings: WritingSettings, device: [String]) -> String {
    settings.translateTo ?? device.first ?? "en"
  }

  /// American and British English are one language here. Simplified and Traditional Chinese are two.
  static func isSame(_ one: String, _ other: String) -> Bool { base(one) == base(other) }

  /// The tag as `NLLanguage` has it: no region, and a script for Chinese only.
  static func base(_ tag: String) -> String {
    let language = Locale.Language(identifier: tag)
    guard let code = language.languageCode?.identifier else { return tag }
    if code == "zh" || code == "yue" {
      let script = language.script ?? Locale.Language(identifier: language.maximalIdentifier).script
      return script?.identifier == "Hant" ? "zh-Hant" : "zh-Hans"
    }
    return code == "no" ? "nb" : code
  }

  private static func recognize(_ text: String, hints: [NLLanguage: Double]) -> (tag: String, sure: Double)? {
    let recognizer = NLLanguageRecognizer()
    recognizer.languageHints = hints
    recognizer.processString(text)
    return recognizer.languageHypotheses(withMaximum: 1).first.map { ($0.key.rawValue, $0.value) }
  }
}
