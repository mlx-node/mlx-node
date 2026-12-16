import Foundation

/// Numbers and times as the desktop app writes them (`packages/dashboard/ui/src/lib/format.ts`).
enum Formats {
  static func count(_ value: Int) -> String { value.formatted(.number.locale(Locale(identifier: "en_US"))) }

  /// `1,284`, then `12.9K`, `4.2M`: steps of 1,000.
  static func short(_ value: Int) -> String {
    value < 10_000 ? count(value) : value < 1_000_000 ? trimmed(Double(value) / 1_000) + "K"
      : trimmed(Double(value) / 1_000_000) + "M"
  }

  /// `<1%` is not zero, and `>99%` is not all.
  static func percent(_ share: Double) -> String {
    let value = share * 100
    if value <= 0 { return "0%" }
    if value >= 100 { return "100%" }
    return value < 0.5 ? "<1%" : value >= 99.5 ? ">99%" : "\(Int(value.rounded()))%"
  }

  static func counted(_ value: Int, _ one: String, _ many: String) -> String {
    "\(count(value)) \(value == 1 ? one : many)"
  }

  /// `11.7K`, `256K`, `1M`: steps of 1,024.
  static func tokens(_ value: Int) -> String {
    let number = Double(value)
    if number < 1_024 { return String(value) }
    if number < 1_048_576 { return trimmed(number / 1_024) + "K" }
    return trimmed(number / 1_048_576) + "M"
  }

  /// How much text fits in that many tokens, in English words, rounded down: "190K words". The desktop's `wordsText`.
  static func words(_ tokens: Int) -> String {
    let words = Double(tokens) * 0.75
    guard words >= 1 else { return "0 words" }
    let step = pow(10, max(0, floor(log10(words)) - 1))
    let value = floor(words / step) * step
    if value < 1_000 { return "\(Int(value)) words" }
    return (value < 1_000_000 ? trimmed(value / 1_000) + "K" : trimmed(value / 1_000_000) + "M") + " words"
  }

  static func bytes(_ value: Double) -> String {
    var number = value
    for unit in ["B", "KB", "MB", "GB"] {
      if number < 1_024 { return (unit == "B" ? String(Int(number)) : decimal(number, 1)) + " " + unit }
      number /= 1_024
    }
    return decimal(number, 1) + " TB"
  }

  static func rate(_ value: Double) -> String { value >= 100 ? count(Int(value.rounded())) : decimal(value, 1) }

  /// `412 ms`, `4 s`, `2m 05s`, `1h 12m`.
  static func duration(ms: Double) -> String {
    if ms < 1_000 { return "\(Int(ms.rounded())) ms" }
    if ms < 10_000 { return trimmed(ms / 1_000) + " s" }
    let seconds = Int((ms / 1_000).rounded())
    if seconds < 60 { return "\(seconds) s" }
    if seconds < 3_600 { return "\(seconds / 60)m \(String(format: "%02d", seconds % 60))s" }
    return "\(seconds / 3_600)h \(seconds / 60 % 60)m"
  }

  static func uptime(_ seconds: TimeInterval) -> String {
    seconds < 60 ? "\(Int(max(0, seconds))) s" : duration(ms: seconds * 1_000)
  }

  static func clock(seconds: Int) -> String { "\(seconds / 60):\(String(format: "%02d", seconds % 60))" }

  /// `now`, `3m`, `2h`, `4d`, then the day.
  static func ago(_ date: Date, now: Date = .now) -> String {
    let seconds = max(0, now.timeIntervalSince(date))
    if seconds < 60 { return "now" }
    if seconds < 3_600 { return "\(Int(seconds / 60))m" }
    if seconds < 86_400 { return "\(Int(seconds / 3_600))h" }
    if seconds < 7 * 86_400 { return "\(Int(seconds / 86_400))d" }
    return date.formatted(.dateTime.month(.abbreviated).day())
  }

  private static func trimmed(_ value: Double) -> String {
    let text = decimal(value, value < 100 ? 1 : 0)
    return text.hasSuffix(".0") ? String(text.dropLast(2)) : text
  }

  private static func decimal(_ value: Double, _ digits: Int) -> String {
    String(format: "%.\(digits)f", locale: Locale(identifier: "en_US"), value)
  }
}
