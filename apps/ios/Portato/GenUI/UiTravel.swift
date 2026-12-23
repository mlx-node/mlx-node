import PortatoKit
import SwiftUI

extension UiWay {
  /// Nil for a cable car: the one of the system runs on rails in the street.
  var symbol: String? {
    switch self {
    case .walk: "figure.walk"
    case .bike: "bicycle"
    case .car: "car"
    case .taxi: "car.side"
    case .bus: "bus"
    case .train: "tram"
    case .metro: "tram.fill.tunnel"
    case .tram: "lightrail"
    case .cablecar: nil
    case .ship: "ferry"
    case .flight: "airplane"
    }
  }

  /// The line of a leg on a map. Its ends are round: a dash is 2 points longer than its number.
  var dashes: [CGFloat] {
    switch self {
    case .walk: [0, 5]
    case .bike: [2.5, 5]
    case .car, .taxi, .bus: []
    case .train, .metro, .tram: [12, 5]
    case .cablecar: [9, 5, 0, 5]
    case .ship: [5, 6]
    case .flight: [1.5, 7]
    }
  }
}

/// How somebody gets to a place, in a square of `side`. The words beside it say it.
struct WayIcon: View {
  let way: UiWay
  let side: CGFloat

  var body: some View {
    Group {
      if let symbol = way.symbol {
        Image(systemName: symbol).font(.system(size: side * 0.8))
      } else {
        CableCar().stroke(style: StrokeStyle(lineWidth: side * 0.073, lineCap: .round, lineJoin: .round))
      }
    }
    .frame(width: side, height: side)
    .accessibilityHidden(true)
  }
}

/// A cabin that hangs from its cable: the desktop's icon, from Lucide.
nonisolated private struct CableCar: Shape {
  func path(in rect: CGRect) -> Path {
    let path = Path { path in
      for (from, to) in [
        (CGPoint(x: 2, y: 9), CGPoint(x: 22, y: 4)), (CGPoint(x: 12, y: 12), CGPoint(x: 12, y: 6.5)),
        (CGPoint(x: 9, y: 12), CGPoint(x: 9, y: 17)), (CGPoint(x: 15, y: 12), CGPoint(x: 15, y: 17)),
        (CGPoint(x: 4, y: 17), CGPoint(x: 20, y: 17)), (CGPoint(x: 10, y: 3), CGPoint(x: 10.01, y: 3)),
        (CGPoint(x: 14, y: 2), CGPoint(x: 14.01, y: 2)),
      ] {
        path.move(to: from)
        path.addLine(to: to)
      }
      path.addRoundedRect(in: CGRect(x: 4, y: 12, width: 16, height: 10), cornerSize: CGSize(width: 3, height: 3))
    }
    let scale = min(rect.width, rect.height) / 24
    return path.applying(CGAffineTransform(a: scale, b: 0, c: 0, d: scale, tx: rect.minX, ty: rect.minY))
  }
}

/// The app that finds a place: Google Maps when it is there, else Apple Maps.
enum MapApp {
  static func open(_ find: String) {
    let app = UIApplication.shared
    if let google = UiMaps.google(find), app.canOpenURL(google) {
      app.open(google)
    } else if let apple = UiMaps.apple(find) {
      app.open(apple)
    }
  }
}

/// The head of a page: a title on a soft tone, with a quiet grid of dots at its end.
struct UiCover: View {
  let part: UiPart
  let scope: UiScope
  @Environment(\.uiCardTitle) private var card
  @Environment(\.colorScheme) private var scheme

  /// Small parts stand side by side. A wide one takes a line of its own.
  private struct Line: Identifiable {
    var parts: [UiPart]
    let isFlow: Bool
    var id: String { parts[0].id }
  }

  private var lines: [Line] {
    UiPart.flat(part.kids).reduce(into: []) { lines, part in
      let isFlow = part.isSmall
      if isFlow, lines.last?.isFlow == true {
        lines[lines.count - 1].parts.append(part)
      } else {
        lines.append(Line(parts: [part], isFlow: isFlow))
      }
    }
  }

  var body: some View {
    let title = part.node.string("title") ?? "", subtitle = part.node.string("subtitle") ?? ""
    let tone = Tone(ui: part.node.props["tone"]), lines = lines
    let shape = RoundedRectangle(cornerRadius: card == nil ? Theme.cardRadius : Theme.panelRadius, style: .continuous)
    let edge = tone == .neutral ? Theme.border : Theme.border.mix(with: tone.color, by: scheme == .dark ? 0.22 : 0.14)
    VStack(alignment: .leading, spacing: 12) {
      VStack(alignment: .leading, spacing: 2) {
        Text(title).font(.display(.title3)).displayTracking(19).foregroundStyle(Theme.foreground)
          .accessibilityAddTraits(.isHeader)
        if !subtitle.isEmpty { Text(subtitle).font(.ui(.subheadline)).foregroundStyle(Theme.secondary) }
      }
      .fixedSize(horizontal: false, vertical: true)
      if !lines.isEmpty {
        VStack(alignment: .leading, spacing: 8) {
          ForEach(lines) { line in
            if line.isFlow {
              FlowLayout(spacing: 8) { UiKids(parts: line.parts, scope: scope) }
            } else {
              UiKids(parts: line.parts, scope: scope)
            }
          }
        }
        .environment(\.uiCardTitle, title)
        .environment(\.uiHugs, false)
        .environment(\.uiIsOnTone, true)
      }
    }
    .padding(card == nil ? 20 : 16)
    .frame(maxWidth: .infinity, alignment: .leading)
    .background {
      // The dots are strongest at the end and gone where the words start.
      DotGrid(color: tone == .neutral ? Theme.borderStrong : tone.color.opacity(0.36), isFromEnd: true)
        .mask { LinearGradient(colors: [.clear, .black], startPoint: UnitPoint(x: 0.55, y: 0.5), endPoint: .trailing) }
        .background(tone == .neutral ? Theme.muted : tone.fill)
    }
    .clipShape(shape)
    .overlay { shape.strokeBorder(edge, lineWidth: 1) }
    .accessibilityElement(children: .contain)
    .accessibilityLabel(title)
  }
}

extension EnvironmentValues {
  /// The parts stand on a tone: a badge in the same one would not stand out.
  @Entry var uiIsOnTone = false
}

/// Shows a place in a map app. It needs no computer.
struct UiMapLink: View {
  let node: UiNode

  var body: some View {
    if let find = node.string("find") {
      let label = node.words("label"), shown = label.isEmpty ? "Open in Maps" : label
      Button { MapApp.open(find) } label: {
        HStack(spacing: 8) {
          Image(systemName: "mappin.and.ellipse")
          Text(shown).multilineTextAlignment(.leading)
        }
      }
      .buttonStyle(.portato(.secondary, wide: false, scales: true))
      .accessibilityLabel(shown == UiSigns.text(find) ? shown : "\(shown): \(find)")
    }
  }
}
