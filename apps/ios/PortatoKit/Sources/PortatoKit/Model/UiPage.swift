import Foundation

/// A view as a page of its own.
extension UiFenceState {
  /// The nodes that draw, from the top down in the order they are read.
  var drawn: [UiNode] {
    var seen: Set<String> = [], out: [UiNode] = []
    func visit(_ id: String, _ depth: Int) {
      guard depth < 64, let node = nodes[id], !node.hidden, seen.insert(id).inserted else { return }
      out.append(node)
      for kid in node.kids { visit(kid, depth + 1) }
    }
    for root in meta.roots { visit(root, 0) }
    return out
  }

  /// A settled view that draws something.
  public var opensAsPage: Bool { meta.status == .settled && !drawn.isEmpty }

  /// A view of this kind has the button to its page in sight.
  public var isMadeForPage: Bool { drawn.contains { ["Cover", "Tabs", "Route"].contains($0.tag) } }

  public var pageTitle: String {
    let drawn = drawn
    func first(_ tags: Set<String>) -> String? {
      drawn.lazy.filter { tags.contains($0.tag) }
        .compactMap { $0.tag == "Heading" ? $0.text : $0.props["title"]?.string }
        .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.first { !$0.isEmpty }
    }
    return first(["Cover"]) ?? first(["Card", "Route", "Heading"]) ?? "View"
  }
}

/// The tab that shows before the person picks one.
public enum UiFirstTab {
  /// The day of this device, as a `Tab` names it: "2027-03-05".
  public static func day(_ date: Date, in zone: TimeZone = .current) -> String {
    var calendar = Calendar(identifier: .gregorian)
    calendar.timeZone = zone
    let parts = calendar.dateComponents([.year, .month, .day], from: date)
    return String(format: "%04d-%02d-%02d", parts.year ?? 0, parts.month ?? 0, parts.day ?? 0)
  }

  /// The one of today, else the one that the answer opens, else the first.
  public static func pick(_ tabs: [UiNode], today: String) -> String? {
    (tabs.first { $0.props["date"]?.string == today } ?? tabs.first { $0.props["open"]?.bool == true } ?? tabs.first)?.id
  }
}
