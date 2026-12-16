import PortatoKit
import SwiftUI

/// The mark of the company behind a model, as the desktop app shows it (`model-logos.tsx`).
struct ModelMark: View {
  let model: String
  @ScaledMetric private var side: CGFloat

  init(_ model: String, side: CGFloat = 16) {
    self.model = model
    _side = ScaledMetric(wrappedValue: side, relativeTo: .body)
  }

  var body: some View {
    Group {
      if let family = Self.family(model) {
        Image("Models/\(family)").resizable().scaledToFit()
      } else {
        Text(Self.initials(model)).font(.system(size: side * 0.5, weight: .medium))
          .foregroundStyle(Theme.secondary)
          .frame(width: side, height: side)
          .background(Theme.foreground.opacity(0.1), in: .rect(cornerRadius: 3, style: .continuous))
      }
    }
    .frame(width: side, height: side)
    .accessibilityHidden(true)
  }

  /// The order counts: a special name comes before the family that its model is made from.
  private static func family(_ model: String) -> String? {
    let name = model.lowercased()
    let has = { (words: [String]) in words.contains { name.contains($0) } }
    if has(["clairic", "clef", "cloudflare", "systemone", "system-one"]) { return "cloudflare" }
    if has(["hunyuan", "hy4", "hy3", "hy_v4", "/hy-"]) || name.hasPrefix("hy-") { return "hy" }
    if name.contains("gemma") { return "gemma" }
    if has(["lfm", "liquid"]) { return "liquid" }
    if name.contains("ornith") { return "ornith" }
    if has(["agents-a1", "internscience"]) { return "internscience" }
    return has(["qwen", "agentworld"]) ? "qwen" : nil
  }

  private static func initials(_ model: String) -> String {
    let letters = PlainText.lastPart(model).filter { $0.isASCII && ($0.isLetter || $0.isNumber) }
    return letters.isEmpty ? "?" : letters.prefix(2).uppercased()
  }
}

/// One color for each model on every screen. The order in which the phone first saw the models gives the color, and
/// the phone keeps it, so a model that goes away never changes the others.
@MainActor enum ModelColors {
  private static let key = "modelColors"
  private static var names = UserDefaults.standard.stringArray(forKey: key) ?? []

  /// The models of the demo, which the phone does not keep.
  private static var demoNames: [String] = []

  static func look(_ name: String, isDemo: Bool) -> (color: Color, isRing: Bool) {
    if isDemo, !demoNames.contains(name) { demoNames.append(name) }
    let index = isDemo ? demoNames.firstIndex(of: name) : names.firstIndex(of: name) ?? add(name)
    guard let index, index < Theme.series.count * 2 else { return (Theme.seriesOther, false) }
    return (Theme.series[index % Theme.series.count], index >= Theme.series.count)
  }

  private static func add(_ name: String) -> Int? {
    guard !name.isEmpty, names.count < 256 else { return nil }
    names.append(name)
    UserDefaults.standard.set(names, forKey: key)
    return names.count - 1
  }
}

/// A model's name beside numbers, with the model's color.
struct ModelName: View {
  let model: String
  @Environment(\.isDemo) private var isDemo

  var body: some View {
    let look = ModelColors.look(model, isDemo: isDemo)
    HStack(alignment: .firstTextBaseline, spacing: 8) {
      if look.isRing {
        StatusDot(color: .clear).overlay { Circle().strokeBorder(look.color, lineWidth: 2) }
      } else {
        StatusDot(color: look.color)
      }
      Text(PlainText.oneLine(PlainText.lastPart(model))).font(.ui(.subheadline, .medium))
        .lineLimit(1).truncationMode(.middle)
    }
  }
}
