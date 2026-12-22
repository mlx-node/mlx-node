import Foundation

/// The numbers a `Slider` or `NumberField` can hold. A value the person sets is fixed as the host fixes a value it
/// gets, so the phone sends what the host keeps.
public struct UiRange: Sendable, Equatable {
  public let min: Double?
  public let max: Double?
  public let step: Double

  public init(min: Double?, max: Double?, step: Double?) {
    self.min = min
    self.max = min.flatMap { low in max.map { Swift.max(low, $0) } } ?? max
    self.step = step.flatMap { $0 > 0 ? $0 : nil } ?? 1
  }

  /// A `Slider` without ends goes from 0 to 100.
  public init(_ node: UiNode) {
    let slider = node.tag == "Slider"
    let min = node.props["min"]?.double, max = node.props["max"]?.double
    self.init(min: slider ? min ?? 0 : min, max: slider ? max ?? 100 : max, step: node.props["step"]?.double)
  }

  /// The value before anyone sets it.
  public var start: Double { min ?? 0 }

  /// Where the steps count from (`grid_start` in the engine): a `min` under one step that does not reach `max` in whole
  /// steps is only a limit, so 1,000 to 1,000,000 by 5,000 goes 5,000, 10,000.
  private var gridStart: Double {
    guard let min, let max else { return min ?? 0 }
    let steps = (max - min) / step
    return min > 0 && min < step && abs(steps - steps.rounded()) >= 1e-9 ? 0 : min
  }

  /// The next line of the steps, from a value between two lines too.
  public func next(_ value: Double, up: Bool) -> Double {
    let line = (value - gridStart) / step
    return snap(gridStart + (up ? (line + 1e-7).rounded(.down) + 1 : (line - 1e-7).rounded(.up) - 1) * step)
  }

  /// A value the person set. An end, or past it, is that end; between them it snaps to the steps. Float noise is rounded off only below 1e6, where the host rounds it too, before the clamp, so a
  /// `min` with more than 9 decimals is kept.
  public func snap(_ value: Double) -> Double {
    if let max, value >= max { return max }
    if let min, value <= min { return min }
    let base = gridStart
    var fixed = base + ((value - base) / step).rounded() * step
    if abs(fixed) < 1e6 { fixed = (fixed * 1e9).rounded() / 1e9 }
    if let min { fixed = Swift.max(fixed, min) }
    if let max { fixed = Swift.min(fixed, max) }
    return fixed
  }
}
