import Foundation

/// The band of a funnel and what its stages say. The desktop runs the same steps (`arc-x/funnel-chart/funnel.ts`).
public enum UiFunnelShape {
  /// The share of the way to the next stage that a stage stays flat for, at each end.
  private static let flat = 0.26
  /// The thinnest band: a stage of 0 keeps a line.
  private static let thinnest = 2.0
  /// Free points on both sides of the thickest stage.
  private static let free = 8.0

  private static func eased(_ t: Double) -> Double { t * t * t * (t * (t * 6 - 15) + 10) }

  /// The width of the band area beside the words.
  public static func area(width: Double) -> Double { min(220, max(120, width * 0.44)) }

  /// The stages as shares of the thickest one.
  public static func shares(_ values: [Double]) -> [Double] {
    let most = values.reduce(0, max)
    return values.map { most > 0 ? max(0, $0) / most : 0 }
  }

  /// The share at `s` of a band of `length`: flat across each stage, an eased step between two.
  static func share(_ shares: [Double], at s: Double, of length: Double) -> Double {
    guard let first = shares.first, let final = shares.last, length > 0 else { return 0 }
    let at = s / (length / Double(shares.count)) - 0.5, last = shares.count - 1
    if at <= 0 { return first }
    if at >= Double(last) { return final }
    let stage = Int(at), t = at - Double(stage)
    let step = t <= flat ? 0 : t >= 1 - flat ? 1 : eased((t - flat) / (1 - flat * 2))
    return shares[stage] + (shares[stage + 1] - shares[stage]) * step
  }

  /// The thickness at `s` of a band of `length` in an area of `cross`.
  public static func thickness(_ shares: [Double], at s: Double, of length: Double, cross: Double) -> Double {
    max(thinnest, share(shares, at: s, of: length) * (cross - free * 2))
  }

  public struct Step: Sendable, Equatable {
    /// The share of the first stage; nil when that is 0.
    public let ofFirst: String?
    /// The share of the stage before; nil for the first stage and after a stage of 0.
    public let ofBefore: String?
    /// What was lost or gained since the stage before; nil when nothing changed or there is nothing to compare with.
    public let change: String?
    public let isGain: Bool
  }

  public static func steps(_ values: [Double]) -> [Step] {
    let first = values.first ?? 0
    return values.enumerated().map { index, value in
      let before = index == 0 ? 0 : values[index - 1]
      return Step(
        ofFirst: first > 0 ? UiPercent.text(UiPercent.of(value, first)) : nil,
        ofBefore: before > 0 ? UiPercent.text(UiPercent.of(value, before)) : nil,
        change: before > 0 && value != before ? UiPercent.text(UiPercent.of(abs(value - before), before)) : nil,
        isGain: value > before)
    }
  }
}
