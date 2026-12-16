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

/// The host's models by family, and the thinking level of the picked one.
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
  @State private var query = ""

  private var model: Choice<String> { pick.model }
  private var level: Choice<ThinkingLevel> { pick.level }
  private var shownId: String? { model.value ?? modelId }
  private var current: ChatModel? { state?.model(shownId) }

  private var groups: [(base: String, models: [ChatModel])] {
    let words = query.trimmingCharacters(in: .whitespaces)
    let models = (state?.models ?? []).filter { words.isEmpty || $0.id.localizedStandardContains(words) }
    var order: [String] = []
    for model in models.filter(\.isRecommended) + models where !order.contains(model.base) { order.append(model.base) }
    return order.map { base in (base, models.filter { $0.base == base }) }
  }

  var body: some View {
    NavigationStack {
      ScrollView {
        LazyVStack(alignment: .leading, spacing: 20) {
          // Also for a model without levels: the rows must not move under the finger.
          if let current, state?.models.contains(where: { !$0.thinkingLevels.isEmpty }) == true {
            level(current)
          }
          if let off { ProblemLine(text: off, tone: .neutral) }
          ForEach(groups, id: \.base) { group in
            VStack(alignment: .leading, spacing: 8) {
              HStack(spacing: 8) {
                ModelMark(group.models.first?.id ?? group.base)
                GroupLabel(title: PlainText.oneLine(group.base))
              }
              VStack(spacing: 0) {
                ForEach(group.models) { model in
                  if model.id != group.models.first?.id { Divider().overlay(Theme.border) }
                  row(model)
                }
              }
              .card()
            }
          }
          if groups.isEmpty {
            Text(
              query.isEmpty
                ? "No models yet. Download one on your computer to start." : "No model matches “\(query)”."
            )
            .font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
          }
        }
        .padding(20)
      }
      .background(Theme.surface)
      .navigationTitle("Model")
      .navigationBarTitleDisplayMode(.inline)
      .modifier(SearchWhenLong(query: $query, count: state?.models.count ?? 0))
      .toolbar {
        ToolbarItem(placement: .topBarTrailing) { Button("Close", systemImage: "xmark") { dismiss() } }
      }
    }
    .foregroundStyle(Theme.foreground)
    .presentationDetents([.medium, .large])
    .presentationDragIndicator(.visible)
    .sensoryFeedback(.selection, trigger: shownId)
    .sensoryFeedback(.selection, trigger: level.value ?? thinking)
    .sensoryFeedback(.error, trigger: model.failures + level.failures)
  }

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

  private func row(_ model: ChatModel) -> some View {
    let isPicked = model.id == shownId
    return Button {
      if !isPicked { self.model.pick(model.id, send: pickModel) }
    } label: {
      HStack(spacing: 12) {
        VStack(alignment: .leading, spacing: 3) {
          TaggedTitle(
            title: model.variant.isEmpty ? model.base : model.variant, tag: model.isRecommended ? "Recommended" : nil
          )
          .font(.ui(.body))
          Text(facts(model)).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
          if state?.resident.contains(model.id) == true {
            StateBadge(text: "In memory", tone: .success)
          }
          if let problem = self.model.problem, problem.value == model.id {
            ProblemLine(text: problem.text)
          }
        }
        Spacer(minLength: 0)
        if isPicked {
          if self.model.isSlow { ProgressView().controlSize(.small) }
          Image(systemName: "checkmark").font(.ui(.body, .medium))
        }
      }
      .opacity(off == nil || isPicked ? 1 : 0.5)
      .padding(.horizontal, 16)
      .padding(.vertical, 12)
      .contentShape(.rect)
    }
    .buttonStyle(.plain)
    .disabled(off != nil)
    .accessibilityAddTraits(isPicked ? .isSelected : [])
  }

  private func facts(_ model: ChatModel) -> String {
    [
      model.sizeBytes.map(Formats.bytes), model.contextTokens.map { "\(Formats.tokens($0)) context" },
      model.takesImages ? "sees images" : nil,
    ].compactMap { $0 }.joined(separator: " · ")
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
