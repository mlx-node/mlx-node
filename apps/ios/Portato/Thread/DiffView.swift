import PortatoKit
import SwiftUI

/// One changed file: line numbers, and tone fills for added and removed lines.
struct DiffView: View {
  let edit: ToolCall.Edit
  let status: String?
  private let lines: [Line]
  @State private var width: CGFloat = 0

  struct Line: Identifiable {
    enum Kind { case same, added, removed, gap }
    let id: Int
    let kind: Kind
    let old: Int?
    let new: Int?
    let text: String
  }

  init(edit: ToolCall.Edit, status: String?) {
    self.edit = edit
    self.status = status
    lines = Self.lines(edit)
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 8) {
      HStack(alignment: .firstTextBaseline, spacing: 8) {
        Text(PlainText.visible(edit.path)).font(.code(.footnote)).textSelection(.enabled)
        Spacer(minLength: 8)
        if edit.isNew { Text("New file").foregroundStyle(Theme.tertiary) }
        if edit.added > 0 { Text("+\(edit.added)").foregroundStyle(Theme.success) }
        if edit.removed > 0 { Text("−\(edit.removed)").foregroundStyle(Theme.danger) }
      }
      .font(.ui(.footnote))
      if let status { Text(status).font(.ui(.footnote)).foregroundStyle(Theme.warning) }
      if !lines.isEmpty {
        ScrollView(.horizontal) {
          VStack(alignment: .leading, spacing: 0) { ForEach(lines) { row($0) } }
            .fixedSize(horizontal: true, vertical: false)
            .frame(minWidth: width, alignment: .leading)
        }
        .scrollIndicators(.hidden)
        .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { width = $0 }
        .card(radius: Theme.wellRadius)
      }
      if edit.cut > 0 {
        Text(edit.cut == 1 ? "1 more changed line is not shown" : "\(edit.cut) more changed lines are not shown")
          .font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
      }
    }
  }

  private func row(_ line: Line) -> some View {
    HStack(alignment: .firstTextBaseline, spacing: 0) {
      if line.kind == .gap {
        Text(line.text).foregroundStyle(Theme.tertiary).padding(.horizontal, 12)
      } else {
        number(line.old)
        number(line.new)
        Text(line.kind == .added ? "+" : line.kind == .removed ? "−" : " ").frame(width: 18)
          .foregroundStyle(line.kind == .added ? Theme.success : line.kind == .removed ? Theme.danger : Theme.tertiary)
        Text(line.text.isEmpty ? " " : line.text).fixedSize()
        Spacer(minLength: 12)
      }
    }
    .font(.code(.caption))
    .padding(.vertical, 3)
    .frame(maxWidth: .infinity, alignment: .leading)
    .background { Rectangle().fill(fill(line.kind)) }
    .accessibilityElement(children: .ignore)
    .accessibilityLabel(
      (line.kind == .added ? "Added: " : line.kind == .removed ? "Removed: " : "") + line.text)
  }

  private func number(_ value: Int?) -> some View {
    Text(value.map(String.init) ?? "").monospacedDigit().foregroundStyle(Theme.tertiary)
      .frame(width: 38, alignment: .trailing)
  }

  private func fill(_ kind: Line.Kind) -> AnyShapeStyle {
    switch kind {
    case .same: AnyShapeStyle(.clear)
    case .added: AnyShapeStyle(Tone.success.fill)
    case .removed: AnyShapeStyle(Tone.danger.fill)
    case .gap: AnyShapeStyle(Theme.muted)
    }
  }

  private static func lines(_ edit: ToolCall.Edit) -> [Line] {
    var lines: [Line] = []
    var lastOld: Int?
    for hunk in edit.hunks {
      var old = hunk.oldStart
      var new = hunk.newStart
      if let start = old, let last = lastOld, start > last {
        let gap = start - last
        lines.append(
          Line(
            id: lines.count, kind: .gap, old: nil, new: nil,
            text: gap == 1 ? "1 unchanged line" : "\(gap) unchanged lines"))
      }
      for row in hunk.body.split(separator: "\n", omittingEmptySubsequences: false) {
        let text = PlainText.visible(String(row.dropFirst())).replacing("\t", with: "    ")
        switch row.first {
        case "+":
          lines.append(Line(id: lines.count, kind: .added, old: nil, new: new, text: text))
          new = new.map { $0 + 1 }
        case "-":
          lines.append(Line(id: lines.count, kind: .removed, old: old, new: nil, text: text))
          old = old.map { $0 + 1 }
        case " ":
          lines.append(Line(id: lines.count, kind: .same, old: old, new: new, text: text))
          old = old.map { $0 + 1 }
          new = new.map { $0 + 1 }
        default: break
        }
      }
      lastOld = old
    }
    return lines
  }
}
