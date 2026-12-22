import Foundation

/// The dial of up to 4 rings. The desktop runs the same steps (`arc-x/ring-dial/rings.ts`).
public enum UiRingDial {
  /// The dial is drawn in a square of this many units.
  public static let size = 220.0
  private static let outer = 106.0

  public struct Band: Sendable, Equatable {
    public let outer: Double
    public let inner: Double
    /// The radius of the middle of the band.
    public let middle: Double
    /// A multiple of 4, so a tick stands at the top, the right, the bottom and the left.
    public let ticks: Int
  }

  /// The bands from the outside in. Four are thinner, so a number still fits in the middle.
  public static func bands(_ count: Int) -> [Band] {
    let band = count > 3 ? 11.0 : 13, gap = count > 3 ? 6.0 : 7
    return (0..<max(0, count)).map { index in
      let outer = Self.outer - Double(index) * (band + gap), middle = outer - band / 2
      return Band(
        outer: outer, inner: outer - band, middle: middle, ticks: 4 * Int((2 * .pi * middle / 44).rounded()))
    }
  }

  /// The value of a ring as a share of its goal. No value, less than 0 and a goal of 0 have none.
  public static func share(_ value: Double?, max goal: Double) -> Double {
    guard let value, value > 0, goal > 0, (value / goal).isFinite else { return 0 }
    return value / goal
  }

  /// The arc, the second lap over 100%, and the marker as a share of its turn; nil hides the marker.
  public static func arc(_ share: Double) -> (arc: Double, lap: Double, marker: Double?) {
    let share = max(0, share)
    return (min(1, share), min(1, max(0, share - 1)), share > 0.005 ? share.truncatingRemainder(dividingBy: 1) : nil)
  }
}
