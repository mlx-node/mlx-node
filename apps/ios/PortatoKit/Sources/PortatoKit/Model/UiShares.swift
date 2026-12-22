import Foundation

/// The parts of one whole on one bar. The desktop runs the same steps (`arc-x/share-bar/share.ts`).
public enum UiShares {
  /// The share of each value in the sum of the values over 0. A value that is nil, 0 or less has none.
  public static func of(_ values: [Double?]) -> [Double] {
    let parts = values.map { max(0, $0 ?? 0) }
    let total = parts.reduce(0, +)
    return parts.map { total > 0 ? $0 / total : 0 }
  }

  /// Whole percents when all of them are whole, else one decimal for all. A share over 0 that rounds to 0.0% is
  /// `<0.1%`; no share is `0%`.
  public static func texts(_ shares: [Double]) -> [String] {
    let percents = shares.map { $0 * 100 }
    let isWhole = percents.allSatisfy { abs($0 - $0.rounded()) < UiPercent.noise }
    return percents.map { percent in
      if percent <= 0 { return "0%" }
      if isWhole { return "\(Int(percent.rounded()))%" }
      let tenths = UiPercent.tenths(percent)
      return tenths == 0 ? "<0.1%" : UiPercent.decimal(tenths: tenths)
    }
  }

  /// A picked part gets this much of the bar wider.
  private static let grow = 0.045
  /// A thin part that is picked opens for its name and share up to this much of the bar.
  private static let mostForLabel = 0.42
  private static let widest = 0.9

  /// The widths of the parts, as shares of the bar. The picked part is wider, at least as wide as its label needs
  /// (`fit`, a share of the bar too); the others give way in proportion.
  public static func widths(_ shares: [Double], picked: Int?, fit: Double) -> [Double] {
    guard let picked, shares.indices.contains(picked) else { return shares }
    let base = shares[picked]
    guard base > 0, base < 1 else { return shares }
    let grown = min(max(base + grow, min(fit, mostForLabel)), widest)
    guard grown > base else { return shares }
    let rest = (1 - grown) / (1 - base)
    return shares.enumerated().map { $0 == picked ? grown : $1 * rest }
  }

  /// The start and the end of each part.
  public static func edges(_ widths: [Double]) -> [(start: Double, end: Double)] {
    var at = 0.0
    return widths.map { width in
      let start = at
      at = min(1, at + width)
      return (start, at)
    }
  }

  /// The part at `x`, a share of the bar from its start; nil on no part.
  public static func at(_ x: Double, in shares: [Double]) -> Int? {
    edges(shares).enumerated().first { shares[$0] > 0 && x >= $1.start && x < $1.end }?.offset
  }

  public enum Label: Sendable, Equatable { case full, short, none }

  /// What a part of `width` points shows: its name and share, its share, or nothing.
  public static func label(width: Double, name: Double, share: Double) -> Label {
    if width <= 0 { return .none }
    // A picked part is exactly as wide as its label needs, up to the noise of the division.
    let width = width + 0.01
    return width >= name + share + 30 ? .full : width >= share + 26 ? .short : .none
  }
}
