import Foundation

/// The percents of a flow, a ring and a funnel. The desktop writes them the same (`arc-x/chart/percent.ts`).
public enum UiPercent {
  /// Shares come from divisions: one this close to a whole percent is that percent, so 0.3 of 0.1 + 0.2 is 100%.
  static let noise = 1e-6

  /// Tenths of a percent, a half goes up.
  static func tenths(_ percent: Double) -> Int { Int((percent * 10).rounded()) }

  static func decimal(tenths: Int) -> String { "\(tenths / 10).\(tenths % 10)%" }

  /// 0 is `0%`, under 0.05 `<0.1%`, under 10 one decimal without `.0`, from 10 whole, from 99.5 to just under 100
  /// `>99%`, over 100 whole. Nothing reads as full before it is.
  public static func text(_ percent: Double) -> String {
    guard percent > 0 else { return "0%" }
    if percent < 0.05 { return "<0.1%" }
    if percent < 11 {
      let tenths = tenths(percent)
      if tenths < 100 { return tenths % 10 == 0 ? "\(tenths / 10)%" : decimal(tenths: tenths) }
    }
    if percent >= 99.5, percent < 100 - noise { return ">99%" }
    return "\(UiNumbers.text(percent.rounded(), nil))%"
  }

  /// `part` of `whole` as a percent, 0 when there is no whole.
  public static func of(_ part: Double, _ whole: Double) -> Double { whole > 0 ? part / whole * 100 : 0 }
}
