import PortatoKit
import SwiftUI

extension Tone {
  /// The five tones that a view may name. Any other word is `neutral`; `violet` is never one.
  init(ui word: JSON?) {
    switch word?.string {
    case "info": self = .info
    case "success": self = .success
    case "warning": self = .warning
    case "danger": self = .danger
    default: self = .neutral
    }
  }

  /// The mark of a callout in this tone.
  var symbol: String {
    switch self {
    case .success: "checkmark.circle"
    case .warning: "exclamationmark.triangle"
    case .danger: "exclamationmark.octagon"
    default: "info.circle"
    }
  }
}

extension UiNode {
  func string(_ prop: String) -> String? { props[prop]?.string }
  func number(_ prop: String) -> Double? { props[prop]?.double }
  func flag(_ prop: String) -> Bool { props[prop]?.bool == true }

  /// The text of an inline tag: its children, else the prop.
  func words(_ prop: String = "text") -> String {
    if let text, !text.isEmpty { return text }
    return props[prop].map(UiFormat.value) ?? ""
  }
}

nonisolated enum UiFormat {
  /// A number or a string as the desktop shows it.
  static func value(_ json: JSON) -> String {
    switch json {
    case .number(let number): UiNumbers.text(number)
    case .string(let text): text
    case .bool(let isOn): isOn ? "Yes" : "No"
    default: ""
    }
  }

  /// The option that the value names; the first one without a value, none for a value that no option has.
  static func picked(_ options: [(label: String, value: JSON)], _ value: JSON?) -> Int? {
    guard let value else { return options.indices.first }
    return options.firstIndex { $0.value == value }
  }

  /// One option of a `Select` or a `Segmented`: a string, or `{label, value}`.
  static func options(_ json: JSON?) -> [(label: String, value: JSON)] {
    (json?.array ?? []).compactMap { option in
      if let text = option.string { return (UiSigns.text(text), option) }
      guard let fields = option.object, let value = fields["value"], !value.isNull else { return nil }
      return (UiSigns.text(fields["label"].map(Self.value) ?? Self.value(value)), value)
    }
  }
}
