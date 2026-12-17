import PortatoKit
import SwiftUI

struct MarkdownView: View {
  let blocks: [MarkdownBlock]
  var font: Font = .ui(.body)
  var spacing: CGFloat = 12

  var body: some View {
    VStack(alignment: .leading, spacing: spacing) {
      ForEach(blocks) { MarkdownBlockView(block: $0, font: font).equatable() }
    }
    .tint(Theme.accentStrong)
  }
}

struct MarkdownBlockView: View, Equatable {
  let block: MarkdownBlock
  let font: Font

  var body: some View {
    switch block.body {
    case .paragraph(let text): Text(text).font(font).lineSpacing(3).fixedSize(horizontal: false, vertical: true)
    case .heading(let level, let text):
      Text(text).font(heading(level)).fixedSize(horizontal: false, vertical: true)
        .padding(.top, block.id == 0 ? 0 : 6)
        .accessibilityAddTraits(.isHeader)
    case .code(let language, let text): CodeBlock(language: language, text: text)
    case .list(let items, let isLoose): MarkdownList(items: items, isLoose: isLoose, font: font)
    case .quote(let blocks):
      MarkdownView(blocks: blocks, font: font, spacing: 8)
        .foregroundStyle(Theme.secondary)
        .padding(.leading, 14)
        .overlay(alignment: .leading) { Capsule().fill(Theme.border).frame(width: 3) }
    case .table(let table): MarkdownTable(table: table)
    case .rule: Theme.border.frame(height: 1).padding(.vertical, 4)
    }
  }

  private func heading(_ level: Int) -> Font {
    switch level {
    case 1: .display(.title3)
    case 2: .display(.headline)
    default: .ui(.subheadline, .medium)
    }
  }
}

private struct MarkdownList: View {
  let items: [MarkdownBlock.Item]
  let isLoose: Bool
  let font: Font

  var body: some View {
    VStack(alignment: .leading, spacing: isLoose ? 10 : 6) {
      ForEach(Array(items.enumerated()), id: \.offset) { _, item in
        HStack(alignment: .firstTextBaseline, spacing: 8) {
          marker(item.marker).foregroundStyle(Theme.secondary).frame(minWidth: 16, alignment: .trailing)
          MarkdownView(blocks: item.blocks, font: font, spacing: isLoose ? 10 : 6)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
      }
    }
  }

  @ViewBuilder private func marker(_ marker: MarkdownBlock.Item.Marker) -> some View {
    switch marker {
    case .bullet: Text("•").font(font).accessibilityHidden(true)
    case .number(let number): Text("\(number).").font(font).monospacedDigit()
    case .task(let done):
      Image(systemName: done ? "checkmark.square.fill" : "square").font(.ui(.footnote))
        .accessibilityLabel(done ? "Done" : "Not done")
    }
  }
}

struct CodeBlock: View {
  let language: String
  let text: String
  @State private var painter = CodePainter()

  private var known: CodeLanguage? { CodeLanguage(fence: language) }

  var body: some View {
    VStack(alignment: .leading, spacing: 0) {
      HStack {
        Text(known?.name ?? (language.isEmpty ? "Code" : language)).font(.ui(.caption)).foregroundStyle(Theme.tertiary)
        Spacer()
        CopyButton(text: text, label: "Copy code")
      }
      .padding(.leading, 12)
      .frame(height: 36)
      ScrollView(.horizontal) {
        Text(painter.paint(text, known)).font(.code(.footnote)).lineSpacing(3).fixedSize()
          .padding([.horizontal, .bottom], 12)
      }
      .scrollIndicators(.hidden)
    }
    .well()
  }
}

/// A table that scrolls sideways. A long cell wraps instead of making its column very wide.
private struct MarkdownTable: View {
  let table: MarkdownBlock.Table

  var body: some View {
    ScrollView(.horizontal) {
      Grid(alignment: .topLeading, horizontalSpacing: 20, verticalSpacing: 0) {
        row(table.header, isHeader: true)
        ForEach(Array(table.rows.enumerated()), id: \.offset) { _, cells in
          Theme.borderSubtle.frame(height: 1).gridCellUnsizedAxes(.horizontal).gridCellColumns(max(1, table.columns.count))
          row(cells, isHeader: false)
        }
      }
    }
    .scrollIndicators(.hidden)
    .scrollClipDisabled()
  }

  private func row(_ cells: [AttributedString], isHeader: Bool) -> some View {
    GridRow {
      ForEach(Array(cells.enumerated()), id: \.offset) { index, cell in
        CappedWidth(limit: 240) {
          Text(cell).font(.ui(.subheadline, isHeader ? .medium : .regular)).monospacedDigit()
            .foregroundStyle(isHeader ? Theme.secondary : Theme.foreground)
            .multilineTextAlignment(
              index < table.columns.count && table.columns[index] == .trailing ? .trailing : .leading)
        }
        .padding(.vertical, 9)
        .gridColumnAlignment(alignment(index))
      }
    }
  }

  private func alignment(_ index: Int) -> HorizontalAlignment {
    guard index < table.columns.count else { return .leading }
    switch table.columns[index] {
    case .leading: return .leading
    case .center: return .center
    case .trailing: return .trailing
    }
  }
}

private struct CappedWidth: Layout {
  let limit: CGFloat

  nonisolated func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
    guard let view = subviews.first else { return .zero }
    let ideal = view.sizeThatFits(.unspecified)
    return ideal.width <= limit ? ideal : view.sizeThatFits(ProposedViewSize(width: limit, height: nil))
  }

  nonisolated func placeSubviews(
    in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()
  ) {
    subviews.first?.place(at: bounds.origin, proposal: ProposedViewSize(width: bounds.width, height: bounds.height))
  }
}
