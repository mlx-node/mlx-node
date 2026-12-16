import PortatoKit
import SwiftUI

extension ThinkingLevel {
  var name: String { self == .none ? "Off" : rawValue.capitalized }
}

extension ChatModel {
  /// The level that counts: the picked one when the model has it, else the model's own.
  func level(_ picked: ThinkingLevel?) -> ThinkingLevel? {
    guard !thinkingLevels.isEmpty else { return nil }
    return picked.flatMap { thinkingLevels.contains($0) ? $0 : nil } ?? defaultThinking ?? thinkingLevels.last
  }
}

/// A choice that shows at once, while the computer still hears of it. The last tap counts.
@MainActor @Observable
final class Choice<Value: Equatable & Sendable> {
  /// What shows; nil when the computer's own value does.
  private(set) var value: Value?
  private(set) var isSlow = false
  private(set) var problem: (value: Value, text: String)?
  private(set) var failures = 0
  @ObservationIgnored private var sending: Task<Void, Never>?
  /// The computer's value changed since the last send.
  @ObservationIgnored private var hasNews = false

  func pick(_ picked: Value, send: @escaping (Value) async -> String?) {
    value = picked
    problem = nil
    guard sending == nil else { return }
    sending = Task {
      let slow = Task {
        try? await Task.sleep(for: .milliseconds(600))
        if !Task.isCancelled { isSlow = true }
      }
      while let next = value {
        hasNews = false
        let failure = await send(next)
        if value != next { continue }
        if let failure {
          problem = (next, failure)
          failures += 1
        }
        if failure != nil || hasNews { value = nil }
        break
      }
      slow.cancel()
      isSlow = false
      sending = nil
    }
  }

  /// The computer has a new value.
  func settle() { if sending == nil { value = nil } else { hasNews = true } }

  /// Waits until the computer has the last pick. The sentence of a failure, or nil.
  func arrived() async -> String? {
    guard let sending else { return nil }
    await sending.value
    return problem?.text
  }
}

/// The picks of one page. They outlive the sheet, so an older pick cannot end after a newer one.
@MainActor @Observable
final class ModelPick {
  let model = Choice<String>()
  let level = Choice<ThinkingLevel>()

  func arrived() async -> String? {
    if let failure = await model.arrived() { return failure }
    return await level.arrived()
  }
}

extension View {
  func modelSheet(isPresented: Binding<Bool>, _ sheet: ModelSheet) -> some View {
    self.sheet(isPresented: isPresented) { sheet }
      .onChange(of: sheet.modelId) { sheet.pick.model.settle() }
      .onChange(of: sheet.thinking) { sheet.pick.level.settle() }
  }
}

/// The host's models, the builds of the one that was tapped, and the thinking level of the picked one.
struct ModelSheet: View {
  let pick: ModelPick
  let state: HostState?
  let modelId: String?
  let thinking: ThinkingLevel?
  /// Why the model must stay as it is now. The thinking level can change.
  var off: String?
  /// Each gives the sentence of a failure, or nil.
  let pickModel: (String) async -> String?
  let pickThinking: (ThinkingLevel) async -> String?
  @Environment(\.dismiss) private var dismiss
  @State private var path: [Page] = []
  @State private var query = ""
  @State private var moreQuery = ""

  private enum Page: Hashable {
    case builds(String)
    case more
  }

  private var model: Choice<String> { pick.model }
  private var level: Choice<ThinkingLevel> { pick.level }
  private var shownId: String? { model.value ?? modelId }
  private var current: ChatModel? { state?.model(shownId) }

  var body: some View {
    let families = state?.families ?? []
    let recommended = families.filter(\.isRecommended)
    let more = recommended.isEmpty ? [] : families.filter { !$0.isRecommended }
    NavigationStack(path: $path) {
      page("Model") {
        // Also for a model without levels: the rows must not move under the finger.
        if let current, state?.models.contains(where: { !$0.thinkingLevels.isEmpty }) == true {
          level(current)
        }
        if let off { ProblemLine(text: off, tone: .neutral) }
        if !query.isEmpty {
          found(families, query)
        } else if families.isEmpty {
          Text("No models yet. Download one on your computer to start.")
            .font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
        } else {
          list(recommended.isEmpty ? families : recommended, title: recommended.isEmpty ? nil : "Recommended")
          if !more.isEmpty { moreRow(more) }
        }
      }
      .modifier(SearchWhenLong(query: $query, count: families.count))
      .navigationDestination(for: Page.self) { step in
        switch step {
        case .builds(let base):
          page(PlainText.oneLine(base)) {
            if let family = families.first(where: { $0.base == base }) { builds(family) }
          }
        case .more:
          page("More models") {
            if let off { ProblemLine(text: off, tone: .neutral) }
            if moreQuery.isEmpty { list(more) } else { found(more, moreQuery) }
          }
          .modifier(SearchWhenLong(query: $moreQuery, count: more.count))
        }
      }
    }
    .foregroundStyle(Theme.foreground)
    .presentationDetents([.medium, .large])
    .presentationDragIndicator(.visible)
    .sensoryFeedback(.selection, trigger: shownId)
    .sensoryFeedback(.selection, trigger: level.value ?? thinking)
    .sensoryFeedback(.error, trigger: model.failures + level.failures)
    #if DEBUG
      .onAppear {
        if Demo.screen == "work-model-builds" { path = [.builds("Qwen4-35B-A3B")] }
        if Demo.screen == "work-model-more" { path = [.more] }
      }
    #endif
  }

  private func page(_ title: String, @ViewBuilder content: () -> some View) -> some View {
    ScrollView {
      LazyVStack(alignment: .leading, spacing: 20, content: content).padding(20)
    }
    .background(Theme.surface)
    .navigationTitle(title)
    .navigationBarTitleDisplayMode(.inline)
    .toolbar {
      ToolbarItem(placement: .topBarTrailing) { Button("Close", systemImage: "xmark") { dismiss() } }
    }
  }

  // MARK: Thinking

  private func level(_ model: ChatModel) -> some View {
    let levels = model.thinkingLevels
    return VStack(alignment: .leading, spacing: 8) {
      GroupLabel(title: "Thinking")
      Picker(
        "Thinking",
        selection: Binding<ThinkingLevel?>(
          get: {
            levels.isEmpty ? nil : model.level(level.value ?? thinking) ?? ThinkingLevel.none
          },
          set: { if let picked = $0 { level.pick(picked, send: pickThinking) } })
      ) {
        ForEach(levels.isEmpty ? [.none, .low, .medium, .high] : levels, id: \.self) {
          Text($0.name).tag(ThinkingLevel?.some($0))
        }
      }
      .pickerStyle(.segmented)
      .disabled(levels.isEmpty)
      Text(
        levels.isEmpty
          ? "This model has no thinking levels."
          : levels.contains(.none) ? "Less thinking is faster. Off answers at once." : "Less thinking is faster.")
        .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
      if let problem = level.problem { ProblemLine(text: problem.text) }
    }
  }

  // MARK: Models

  @ViewBuilder
  private func found(_ families: [ModelFamily], _ query: String) -> some View {
    let words = query.trimmingCharacters(in: .whitespaces)
    let shown = families.filter { family in
      words.isEmpty || family.builds.contains { $0.id.localizedStandardContains(words) }
        || family.base.localizedStandardContains(words)
    }
    if shown.isEmpty {
      Text("No model matches “\(query)”.").font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
    } else {
      list(shown)
    }
  }

  private func list(_ families: [ModelFamily], title: String? = nil) -> some View {
    VStack(alignment: .leading, spacing: 8) {
      if let title { GroupLabel(title: title) }
      LazyVStack(spacing: 0) {
        ForEach(families) { family in
          if family.id != families.first?.id { Divider().overlay(Theme.border) }
          row(family)
        }
      }
      .card()
      readyNote(families.map { $0.builds.contains(where: isReady) })
    }
  }

  private func isReady(_ model: ChatModel) -> Bool { state?.resident.contains(model.id) == true }

  @ViewBuilder
  private func readyNote(_ rows: [Bool]) -> some View {
    if rows.contains(true), rows.contains(false) {
      Text("A ready model answers right away. The others need time to start.")
        .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
    }
  }

  /// A model with one build is picked here. One with more opens its builds.
  private func row(_ family: ModelFamily) -> some View {
    let isPicked = current?.base == family.base
    let only = family.builds.count == 1 ? family.builds.first : nil
    let isReady = family.builds.contains(where: isReady)
    return Button {
      if let only { choose(only) } else { path.append(.builds(family.base)) }
    } label: {
      HStack(spacing: 12) {
        ModelMark(family.base, side: 22)
        VStack(alignment: .leading, spacing: 3) {
          Text(PlainText.oneLine(family.base)).font(.ui(.body))
          Text(facts(family, picked: isPicked ? current : nil)).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
          if isReady { StateBadge(text: "Ready", tone: .success) }
          if let problem = model.problem, family.builds.contains(where: { $0.id == problem.value }) {
            ProblemLine(text: problem.text)
          }
        }
        Spacer(minLength: 0)
        if isPicked { check }
        if only == nil { chevron }
      }
      .modifier(Row(isDimmed: off != nil && !isPicked))
    }
    .buttonStyle(.plain)
    .disabled(off != nil)
    .accessibilityAddTraits(isPicked ? .isSelected : [])
  }

  private func moreRow(_ families: [ModelFamily]) -> some View {
    let picked = families.first { $0.base == current?.base }
    return Button {
      path.append(.more)
    } label: {
      HStack(spacing: 12) {
        VStack(alignment: .leading, spacing: 3) {
          Text("More models").font(.ui(.body))
          Text(picked.map { PlainText.oneLine($0.base) } ?? "\(families.count) on this computer")
            .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
        }
        Spacer(minLength: 0)
        if picked != nil { check }
        chevron
      }
      .modifier(Row())
      .card()
    }
    .buttonStyle(.plain)
  }

  // MARK: Builds

  @ViewBuilder
  private func builds(_ family: ModelFamily) -> some View {
    if let about = family.about { Text(about).font(.ui(.subheadline)).foregroundStyle(Theme.secondary) }
    if let off { ProblemLine(text: off, tone: .neutral) }
    VStack(spacing: 0) {
      ForEach(family.builds) { model in
        if model.id != family.builds.first?.id { Divider().overlay(Theme.border) }
        row(model)
      }
    }
    .card()
    readyNote(family.builds.map(isReady))
  }

  private func row(_ model: ChatModel) -> some View {
    let isPicked = model.id == shownId
    return Button {
      choose(model)
    } label: {
      HStack(spacing: 12) {
        VStack(alignment: .leading, spacing: 3) {
          TaggedTitle(
            title: model.variant.isEmpty ? model.base : model.variant,
            tag: model.isRecommendedBuild ? "Recommended" : nil
          )
          .font(.ui(.body))
          Text(facts(model)).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
          if isReady(model) { StateBadge(text: "Ready", tone: .success) }
        }
        Spacer(minLength: 0)
        if isPicked { check }
      }
      .modifier(Row(isDimmed: off != nil && !isPicked))
    }
    .buttonStyle(.plain)
    .disabled(off != nil)
    .accessibilityAddTraits(isPicked ? .isSelected : [])
  }

  /// The first page shows the pick, its thinking levels, and a failure.
  private func choose(_ model: ChatModel) {
    if model.id != shownId { self.model.pick(model.id, send: pickModel) }
    path = []
  }

  // MARK: Words

  @ViewBuilder
  private var check: some View {
    if model.isSlow { ProgressView().controlSize(.small) }
    Image(systemName: "checkmark").font(.ui(.body, .medium))
  }

  private var chevron: some View {
    Image(systemName: "chevron.right").font(.ui(.footnote, .medium)).foregroundStyle(Theme.tertiary)
      .accessibilityHidden(true)
  }

  /// The build that the row stands for, else how many there are.
  private func facts(_ family: ModelFamily, picked: ChatModel?) -> String {
    if family.builds.count == 1, let only = family.builds.first {
      return [only.variant, facts(only)].filter { !$0.isEmpty }.joined(separator: " · ")
    }
    let context = (picked?.contextTokens ?? family.builds.compactMap(\.contextTokens).max())
      .map { "\(Formats.tokens($0)) context" }
    let first = picked?.variant ?? "\(family.builds.count) quantizations"
    return [first, picked?.sizeBytes.map(Formats.bytes), context].compactMap { $0 }.joined(separator: " · ")
  }

  private func facts(_ model: ChatModel) -> String {
    [
      model.sizeBytes.map(Formats.bytes), model.contextTokens.map { "\(Formats.tokens($0)) context" },
      model.takesImages ? "sees images" : nil,
    ].compactMap { $0 }.joined(separator: " · ")
  }

  private struct Row: ViewModifier {
    var isDimmed = false
    func body(content: Content) -> some View {
      content
        .opacity(isDimmed ? 0.5 : 1)
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
        .contentShape(.rect)
    }
  }
}

private struct SearchWhenLong: ViewModifier {
  @Binding var query: String
  let count: Int
  func body(content: Content) -> some View {
    if count > 8 { content.searchable(text: $query, prompt: "Search models") } else { content }
  }
}

extension HostState? {
  /// The model's name without its quantization.
  func modelName(_ id: String?) -> String {
    guard let id, !id.isEmpty else { return "" }
    return self?.model(id)?.base ?? PlainText.lastPart(id)
  }
}
