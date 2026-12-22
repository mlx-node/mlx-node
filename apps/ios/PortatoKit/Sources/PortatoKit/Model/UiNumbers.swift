import Foundation

/// How the numbers of one place in a view (a stat, a column, a chart) read. The desktop reads them the same
/// (`numberStyle` in `gen-ui/scope.ts`).
public struct UiNumberStyle: Sendable, Equatable {
  /// All of them can be years, and they have no unit: 2026, not 2,026.
  public var years: Bool
  /// Money with cents: $1,580.50, not $1,580.5.
  public var cents: Bool

  public init(_ values: [Double], unit: String?) {
    years =
      !values.isEmpty && (unit ?? "").isEmpty
      && values.allSatisfy { $0 == $0.rounded() && (1900...2100).contains($0) }
    cents = UiNumbers.isMoney(unit) && values.contains { UiNumbers.tidy($0) != $0.rounded() }
  }
}

/// The numbers of a view as text, always in the en-US form that the model and the engine write.
public enum UiNumbers {
  private static let locale = Locale(identifier: "en_US")
  /// A half goes away from zero, as in the engine and on the desktop.
  private static let half = FloatingPointRoundingRule.toNearestOrAwayFromZero

  static func isMoney(_ unit: String?) -> Bool {
    guard let unit, unit.count == 1 else { return false }
    return "$£¥€₹₩".contains(unit)
  }

  /// Up to 4 decimals as they are; a longer tail is cut to 2, or to 3 digits under 1 (`tidy` in the engine's
  /// `format.rs`).
  static func tidy(_ value: Double) -> Double {
    if value == value.rounded() || rounded(value, 4) == value { return value }
    let size = abs(value)
    return rounded(value, size >= 1 ? 2 : 2 - Int(log10(size).rounded(.down)))
  }

  private static func rounded(_ value: Double, _ digits: Int) -> Double {
    let scale = pow(10, Double(digits))
    return (value * scale).rounded() / scale
  }

  public static func text(_ value: Double, _ style: UiNumberStyle? = nil) -> String {
    let style = style ?? UiNumberStyle([value], unit: nil)
    let number = FloatingPointFormatStyle<Double>.number.locale(locale)
    if style.years { return value.formatted(number.grouping(.never)) }
    return tidy(value).formatted(number.precision(.fractionLength(style.cents ? 2...2 : 0...15)).rounded(rule: half))
  }

  /// A tick of a chart's axis: 3M, 250K.
  public static func tick(_ value: Double) -> String {
    if abs(value) < 10_000 { return text(value) }
    return value.formatted(
      .number.locale(locale).notation(.compactName).precision(.fractionLength(0...2)).rounded(rule: half))
  }

  /// A currency sign goes before the number (-$250), `%` and `°C` follow it with no space, any other unit after a
  /// space. A text that has the unit already stays as it is.
  public static func withUnit(_ text: String, _ unit: String?) -> String {
    guard let unit, !unit.isEmpty, !text.isEmpty, !text.hasPrefix(unit), !text.hasSuffix(unit) else { return text }
    if isMoney(unit) { return text.hasPrefix("-") ? "-\(unit)\(text.dropFirst())" : unit + text }
    return unit.hasPrefix("%") || unit.hasPrefix("°") ? text + unit : "\(text) \(unit)"
  }

  /// A column head with its unit. "Done %" and "Weight (g)" name it already.
  public static func head(_ label: String, _ unit: String) -> String {
    if unit.isEmpty || label.contains("(\(unit))") { return label }
    let isSign = isMoney(String(unit.prefix(1))) || unit.hasPrefix("%") || unit.hasPrefix("°")
    return isSign && label.contains(unit) ? label : "\(label) (\(unit))"
  }

  /// The reading of a `Stat` and the unit that stands after it: a currency sign is a part of the reading. The dash of
  /// a value that failed has no unit.
  public static func reading(_ value: JSON, unit: String?) -> (text: String, unit: String?) {
    let number = value.double.map { text($0, UiNumberStyle([$0], unit: unit)) } ?? value.string ?? ""
    if number == "—" { return (number, nil) }
    if isMoney(unit) { return (withUnit(number, unit), nil) }
    guard let unit, !unit.isEmpty, !number.hasSuffix(unit) else { return (number, nil) }
    return (number, unit)
  }

  /// The number of `$1,200` or `4%`, for a sort. Nil for any other text.
  public static func number(in text: String) -> Double? {
    var digits = text.trimmingCharacters(in: .whitespaces)[...]
    if digits.hasSuffix("%") { digits = digits.dropLast() }
    var isNegative = false
    while let first = digits.first, "+-−$£¥€₹₩".contains(first) {
      if first == "-" || first == "−" { isNegative = true }
      digits = digits.dropFirst()
    }
    guard digits.first?.isASCII == true, digits.first?.isNumber == true,
      digits.allSatisfy({ $0.isASCII && ($0.isNumber || $0 == "." || $0 == ",") }),
      let number = Double(digits.filter { $0 != "," })
    else { return nil }
    return isNegative ? -number : number
  }

  /// What a person types into a number field on a keyboard with the decimal sign of `locale`.
  public static func typed(_ text: String, locale: Locale = .current) -> Double? {
    let group = locale.groupingSeparator ?? ",", decimal = locale.decimalSeparator ?? "."
    let plain = text.replacing(group, with: "").replacing(decimal, with: ".").trimmingCharacters(in: .whitespaces)
    guard let number = Double(plain), number.isFinite else { return nil }
    return number
  }

  /// The text a number field starts with when a person edits it: no groups, the decimal sign of `locale`.
  public static func editable(_ value: Double, locale: Locale = .current) -> String {
    value.formatted(.number.locale(locale).grouping(.never).precision(.fractionLength(0...9)))
  }
}
