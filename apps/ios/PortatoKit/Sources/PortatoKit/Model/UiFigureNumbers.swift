import Foundation

/// The numbers of a chart with no axis. They share one style. A unit that is a sign (`$`, `%`, `°C`) is a part of each
/// number; any other unit stands once, in the line over the plot, and behind the numbers of a tip.
public struct UiFigureNumbers: Sendable, Equatable {
  private let style: UiNumberStyle
  private let unit: String
  private let isSign: Bool

  public init(_ values: [Double], unit: String?) {
    var style = UiNumberStyle(values, unit: unit)
    style.years = false
    self.style = style
    self.unit = unit ?? ""
    isSign = UiNumbers.isMoney(unit) || self.unit.hasPrefix("%") || self.unit.hasPrefix("°")
  }

  /// The unit for the line over the plot, nil when the numbers carry it.
  public var line: String? { unit.isEmpty || isSign ? nil : unit }

  /// The number at a mark.
  public func label(_ value: Double) -> String { isSign ? full(value) : UiNumbers.text(value, style) }

  /// The number with its unit, for a tip and for VoiceOver.
  public func full(_ value: Double) -> String { UiNumbers.withUnit(UiNumbers.text(value, style), unit) }
}
