import PortatoKit
import SwiftUI

/// A booking on a ticket: what it is for, then, under the dotted line between two notches, its code and its facts.
struct UiTicket: View {
  let part: UiPart
  let scope: UiScope
  @Environment(\.uiCardTitle) private var card
  @Environment(\.dynamicTypeSize) private var size
  @ScaledMetric(relativeTo: .subheadline) private var tile: CGFloat = 32

  private var kind: (name: String, symbol: String) {
    let kind = part.node.string("kind") ?? ""
    if let way = UiWay(rawValue: kind), let symbol = way.symbol { return (kind.capitalized, symbol) }
    return switch kind {
    case "hotel": ("Hotel", "bed.double")
    case "event": ("Event", "calendar")
    case "food": ("Restaurant", "fork.knife")
    default: ("Ticket", "ticket")
    }
  }

  var body: some View {
    let code = part.node.string("code") ?? "", items = part.kids.filter { $0.node.tag == "Item" }
    let hasMore = !code.isEmpty || !items.isEmpty, radius = card == nil ? Theme.panelRadius : Theme.wellRadius
    let broken = part.kids.filter { $0.node.tag == "Broken" }
    VStack(alignment: .leading, spacing: 8) {
      VStack(spacing: 0) {
        head
          .padding(.top, 12)
          .padding(.bottom, hasMore ? 14 : 12)
          .padding(.horizontal, 16)
          .background { TicketHalf(radius: radius, notch: hasMore ? .bottom : nil).paper }
        if hasMore {
          VStack(alignment: .leading, spacing: 0) {
            if !code.isEmpty { TicketCode(code: code) }
            // The first and the last row end with their words.
            if !items.isEmpty {
              UiKeyValue(part: part, scope: scope, empty: "—").padding(.top, code.isEmpty ? -8 : 0).padding(.bottom, -8)
            }
          }
          .frame(maxWidth: .infinity, alignment: .leading)
          .padding(.top, 14)
          .padding(.bottom, 12)
          .padding(.horizontal, 16)
          .background { TicketHalf(radius: radius, notch: .top).paper }
          .overlay(alignment: .top) { TearLine().padding(.horizontal, 16) }
        }
      }
      if !broken.isEmpty { UiKids(parts: broken, scope: scope) }
    }
    .accessibilityElement(children: .contain)
    .accessibilityLabel(part.node.string("title") ?? "")
  }

  private var head: some View {
    let title = part.node.string("title") ?? "", time = part.node.string("time") ?? "", kind = kind
    let layout =
      size.isAccessibilitySize
      ? AnyLayout(VStackLayout(alignment: .leading, spacing: 8)) : AnyLayout(HStackLayout(alignment: .top, spacing: 12))
    return layout {
      Image(systemName: kind.symbol)
        .font(.ui(.subheadline))
        .foregroundStyle(Theme.secondary)
        .frame(width: tile, height: tile)
        .background(Theme.muted, in: .rect(cornerRadius: Theme.wellRadius, style: .continuous))
      VStack(alignment: .leading, spacing: 0) {
        Text(title).font(.ui(.subheadline, .medium)).foregroundStyle(Theme.foreground)
        if !time.isEmpty { Text(time).font(.ui(.footnote)).monospacedDigit().foregroundStyle(Theme.secondary) }
      }
      .fixedSize(horizontal: false, vertical: true)
      .frame(minHeight: tile)
    }
    .frame(maxWidth: .infinity, alignment: .leading)
    .accessibilityElement(children: .ignore)
    .accessibilityLabel([kind.name, title, time].filter { !$0.isEmpty }.joined(separator: ", "))
    .accessibilityAddTraits(.isHeader)
  }
}

private struct TicketCode: View {
  let code: String
  /// The width of the copy icon.
  @ScaledMetric(relativeTo: .footnote) private var icon: CGFloat = 18

  var body: some View {
    HStack(spacing: 0) {
      Text(UiSigns.text(code)).font(.code(.subheadline, .medium)).foregroundStyle(Theme.foreground)
        .fixedSize(horizontal: false, vertical: true)
      // The icon stands 4 points after the code. Its touch area reaches past the line.
      CopyButton(text: code, label: "Copy the code")
        .padding(.leading, min(4, 4 - (44 - icon) / 2))
        .padding(.vertical, -12)
    }
    .accessibilityElement(children: .ignore)
    .accessibilityLabel(code)
    .accessibilityAction(named: "Copy the code") {
      UIPasteboard.general.string = code
      AccessibilityNotification.Announcement("Copied").post()
    }
  }
}

/// One half of a ticket. It loses a quarter circle at both ends of the dotted line, and has no edge along that line.
nonisolated private struct TicketHalf: Shape {
  let radius: CGFloat
  /// The side of the dotted line; nil for a ticket with one half.
  let notch: VerticalEdge?
  private static let hole: CGFloat = 8

  /// The half with its color and its edge, which stands in it as that of a card does.
  @MainActor var paper: some View {
    fill(Theme.surface).overlay { stroke(Theme.border, lineWidth: 2).clipShape(self) }
  }

  func path(in rect: CGRect) -> Path {
    guard let notch else { return Path(roundedRect: rect, cornerRadius: radius, style: .continuous) }
    // With the line at the bottom.
    let path = Path { path in
      path.move(to: CGPoint(x: rect.minX + Self.hole, y: rect.maxY))
      path.addRelativeArc(
        center: CGPoint(x: rect.minX, y: rect.maxY), radius: Self.hole, startAngle: .zero, delta: .degrees(-90))
      for (corner, next) in [
        (CGPoint(x: rect.minX, y: rect.minY), CGPoint(x: rect.maxX, y: rect.minY)),
        (CGPoint(x: rect.maxX, y: rect.minY), CGPoint(x: rect.maxX, y: rect.maxY)),
      ] {
        path.addArc(tangent1End: corner, tangent2End: next, radius: radius)
      }
      path.addRelativeArc(
        center: CGPoint(x: rect.maxX, y: rect.maxY), radius: Self.hole, startAngle: .degrees(-90), delta: .degrees(-90))
    }
    if notch == .bottom { return path }
    return path.applying(CGAffineTransform(a: 1, b: 0, c: 0, d: -1, tx: 0, ty: rect.minY + rect.maxY))
  }
}

/// Dots over the seam of the two halves.
private struct TearLine: View {
  private static let dot: CGFloat = 2.5

  var body: some View {
    Canvas { context, size in
      let count = max(2, Int((size.width - Self.dot) / 8) + 1), step = (size.width - Self.dot) / CGFloat(count - 1)
      let dots = Path { path in
        for index in 0..<count {
          path.addEllipse(in: CGRect(x: CGFloat(index) * step, y: 0, width: Self.dot, height: Self.dot))
        }
      }
      context.fill(dots, with: .color(Theme.borderStrong))
    }
    .frame(height: Self.dot)
    .offset(y: -Self.dot / 2)
    .accessibilityHidden(true)
  }
}
