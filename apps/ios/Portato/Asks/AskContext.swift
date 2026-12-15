import PortatoKit
import SwiftUI

/// What every card needs: the request, where it stands, and the way to answer it.
struct AskContext {
  let interaction: Interaction
  let hostName: String
  let folder: String?
  /// The temp folder that Auto covers on the host.
  let temp: String?
  let mode: PermissionMode
  let count: Int
  /// The most height a card may take.
  let room: CGFloat
  let isSending: Bool
  let problem: String?
  /// Sends the answer; `receipt` is the line that stays for a moment in place of the card.
  let send: (_ answer: InteractionAnswer, _ receipt: String, _ tone: Tone) async -> AnswerResult?

  /// Who asks when it is not the conversation's own agent, and where.
  var meta: String? {
    var parts: [String] = []
    if let from = interaction.from {
      let run = interaction.fromRun.map { " · \(PlainText.oneLine($0))" } ?? ""
      parts.append(
        run.isEmpty ? "Asked by agent \(PlainText.oneLine(from))" : "Asked by \(PlainText.oneLine(from))\(run)")
    }
    if let elsewhere = interaction.fromFolder {
      parts.append("Works in \(PlainText.oneLine(elsewhere))")
    } else if let folder {
      parts.append("in \(PlainText.oneLine(folder))")
    }
    return parts.isEmpty ? nil : parts.joined(separator: ", ")
  }
}

/// An Allow button counts only after the card was on screen for a moment, so that a second tap meant for the card
/// before does not answer the next one.
struct CardArm {
  private let shownAt = ContinuousClock.now
  var isReady: Bool { shownAt.duration(to: .now) >= .milliseconds(600) }
}

struct AskReveal: Equatable {
  let part: Int
  /// Counts up, so that the same part can come into view again.
  let turn: Int
}

/// The frame of a card. Its content scrolls when it is long; its buttons stay in view.
struct AskCard<Content: View, Buttons: View, Extra: View>: View {
  let icon: String
  let title: String
  let ask: AskContext
  var showsMeta = true
  /// The part of the content that comes into view when this changes.
  var reveal: AskReveal?
  @ViewBuilder let extra: Extra
  @ViewBuilder let content: Content
  @ViewBuilder let buttons: Buttons
  @Environment(\.accessibilityReduceMotion) private var reduce
  @State private var contentHeight: CGFloat = 0
  @State private var buttonHeight: CGFloat = 0

  private var room: CGFloat { max(120, ask.room - buttonHeight) }

  var body: some View {
    VStack(alignment: .leading, spacing: 0) {
      ScrollViewReader { scroll in
        ScrollView {
          VStack(alignment: .leading, spacing: 12) {
            header
            content
            if let problem = ask.problem { ProblemLine(text: problem) }
          }
          .padding(.horizontal, 16)
          .padding(.top, 14)
          .padding(.bottom, 12)
          .frame(maxWidth: .infinity, alignment: .leading)
          .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { contentHeight = $0 }
        }
        .onChange(of: reveal) { _, reveal in
          guard let reveal else { return }
          withAnimation(Motion.pick(Motion.smooth, reduce: reduce)) { scroll.scrollTo(reveal.part, anchor: .center) }
        }
      }
      .frame(height: min(contentHeight, room))
      .scrollBounceBehavior(.basedOnSize)
      .overlay(alignment: .bottom) { if contentHeight > room { Theme.border.frame(height: 1) } }
      VStack(spacing: 8) { buttons }
        .fixedSize(horizontal: false, vertical: true)
        .padding(.horizontal, 16)
        .padding(.bottom, 14)
        .padding(.top, contentHeight > room ? 12 : 2)
        .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { buttonHeight = $0 }
    }
    .disabled(ask.isSending)
    .card(radius: 20, border: Theme.warning.opacity(0.4))
    .accessibilityElement(children: .contain)
    .accessibilityLabel(title)
  }

  private var header: some View {
    HStack(alignment: .firstTextBaseline, spacing: 10) {
      Image(systemName: icon).foregroundStyle(Theme.warning).accessibilityHidden(true)
      VStack(alignment: .leading, spacing: 2) {
        Text(title).font(.body.weight(.semibold)).accessibilityAddTraits(.isHeader)
        if showsMeta, let meta = ask.meta {
          Text(meta).font(.footnote).foregroundStyle(Theme.secondary)
        }
      }
      Spacer(minLength: 0)
      if ask.count > 1 {
        Text("1 of \(ask.count)").font(.footnote).monospacedDigit().foregroundStyle(Theme.tertiary)
          .contentTransition(.numericText())
      }
      extra
    }
  }
}

extension AskCard where Extra == EmptyView {
  init(
    icon: String, title: String, ask: AskContext, showsMeta: Bool = true, reveal: AskReveal? = nil,
    @ViewBuilder content: () -> Content, @ViewBuilder buttons: () -> Buttons
  ) {
    self.init(
      icon: icon, title: title, ask: ask, showsMeta: showsMeta, reveal: reveal, extra: { EmptyView() },
      content: content, buttons: buttons)
  }
}

/// The answers side by side in equal widths. When one does not fit on a line, they stack with the last one on top.
nonisolated struct AskButtons: Layout {
  var spacing: CGFloat = 8

  func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
    let width = proposal.width ?? 320
    let frames = frames(width, subviews)
    return CGSize(width: width, height: frames.map(\.maxY).max() ?? 0)
  }

  func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
    for (view, frame) in zip(subviews, frames(bounds.width, subviews)) {
      view.place(at: CGPoint(x: bounds.minX + frame.minX, y: bounds.minY + frame.minY), proposal: .init(frame.size))
    }
  }

  private func frames(_ width: CGFloat, _ subviews: Subviews) -> [CGRect] {
    let count = CGFloat(subviews.count)
    guard count > 0 else { return [] }
    let column = (width - spacing * (count - 1)) / count
    if subviews.allSatisfy({ $0.sizeThatFits(.unspecified).width <= column }) {
      let height = subviews.map { $0.sizeThatFits(.init(width: column, height: nil)).height }.max() ?? 0
      return subviews.indices.map {
        CGRect(x: CGFloat($0) * (column + spacing), y: 0, width: column, height: height)
      }
    }
    var y: CGFloat = 0
    var frames = Array(repeating: CGRect.zero, count: subviews.count)
    for index in subviews.indices.reversed() {
      let height = subviews[index].sizeThatFits(.init(width: width, height: nil)).height
      frames[index] = CGRect(x: 0, y: y, width: width, height: height)
      y += height + spacing
    }
    return frames
  }
}

/// A value of the agent, whole. Over eight lines it scrolls in place, and it opens in a sheet.
struct AskWell: View {
  let title: String
  let text: String
  @State private var height: CGFloat = 0
  @State private var isOpen = false
  @ScaledMetric(relativeTo: .footnote) private var line: CGFloat = 20

  private var shown: String { text.isEmpty ? "(empty)" : PlainText.visible(text) }
  private var limit: CGFloat { line * 8 + 24 }
  private var isLong: Bool { height > limit }

  var body: some View {
    VStack(alignment: .leading, spacing: 6) {
      HStack(alignment: .firstTextBaseline) {
        Text(title).font(.footnote).foregroundStyle(Theme.secondary)
        Spacer()
        if isLong {
          Button("Show all") { isOpen = true }.font(.footnote.weight(.medium)).buttonStyle(.plain)
            .foregroundStyle(Theme.info)
            .accessibilityLabel("Show all of the \(title.lowercased())")
        }
      }
      ScrollView {
        Text(shown).font(.footnote.monospaced()).lineSpacing(2)
          .frame(maxWidth: .infinity, alignment: .leading)
          .padding(12)
          .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { height = $0 }
      }
      .frame(height: min(max(height, 40), limit))
      .scrollBounceBehavior(.basedOnSize)
      .well()
      if isLong {
        Text("Scroll to see all of it.").font(.caption).foregroundStyle(Theme.tertiary)
      }
    }
    .sheet(isPresented: $isOpen) { ExactSheet(title: title, text: shown) }
  }
}

struct ExactSheet: View {
  let title: String
  let text: String
  @Environment(\.dismiss) private var dismiss

  var body: some View {
    NavigationStack {
      ScrollView {
        Text(text).font(.footnote.monospaced()).lineSpacing(3).textSelection(.enabled)
          .frame(maxWidth: .infinity, alignment: .leading)
          .padding(20)
      }
      .background(Theme.surface)
      .navigationTitle(title)
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        ToolbarItem(placement: .topBarTrailing) { Button("Close", systemImage: "xmark") { dismiss() } }
      }
    }
    .foregroundStyle(Theme.foreground)
  }
}

struct AskNote: View {
  let text: String
  init(_ text: String) { self.text = text }
  var body: some View {
    Text(text).font(.footnote).foregroundStyle(Theme.secondary).fixedSize(horizontal: false, vertical: true)
  }
}
