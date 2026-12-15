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

/// The host's models by family, and the thinking level of the picked one.
struct ModelSheet: View {
  let state: HostState?
  let modelId: String?
  let thinking: ThinkingLevel?
  /// Each gives the sentence of a failure, or nil.
  let pickModel: (String) async -> String?
  let pickThinking: (ThinkingLevel) async -> String?
  @Environment(\.dismiss) private var dismiss
  @State private var query = ""
  @State private var waiting: String?
  @State private var problem: String?

  private var current: ChatModel? { state?.model(modelId) }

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
          if let current, !current.thinkingLevels.isEmpty { level(current) }
          if let problem { ProblemLine(text: problem) }
          ForEach(groups, id: \.base) { group in
            VStack(alignment: .leading, spacing: 8) {
              CardHeading(title: PlainText.oneLine(group.base))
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
            .font(.subheadline).foregroundStyle(Theme.secondary)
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
    .sensoryFeedback(.selection, trigger: modelId)
    .sensoryFeedback(.selection, trigger: thinking)
    .sensoryFeedback(.error, trigger: problem) { _, problem in problem != nil }
  }

  private func level(_ model: ChatModel) -> some View {
    VStack(alignment: .leading, spacing: 8) {
      CardHeading(title: "Thinking")
      Picker(
        "Thinking",
        selection: Binding(
          get: { model.level(thinking) ?? .none },
          set: { level in Task { problem = await pickThinking(level) } })
      ) {
        ForEach(model.thinkingLevels, id: \.self) { Text($0.name).tag($0) }
      }
      .pickerStyle(.segmented)
      Text(
        model.thinkingLevels.contains(.none)
          ? "Less thinking is faster. Off answers at once." : "Less thinking is faster.")
        .font(.footnote).foregroundStyle(Theme.secondary)
    }
  }

  private func row(_ model: ChatModel) -> some View {
    Button {
      guard waiting == nil, model.id != modelId else { return }
      waiting = model.id
      Task {
        problem = await pickModel(model.id)
        waiting = nil
      }
    } label: {
      HStack(spacing: 12) {
        VStack(alignment: .leading, spacing: 3) {
          TaggedTitle(
            title: model.variant.isEmpty ? model.base : model.variant, tag: model.isRecommended ? "Recommended" : nil
          )
          .font(.body)
          Text(facts(model)).font(.footnote).foregroundStyle(Theme.secondary)
          if state?.resident.contains(model.id) == true {
            HStack(alignment: .firstTextBaseline, spacing: 5) {
              StatusDot(color: Theme.success, size: 6)
              Text("In memory")
            }
            .font(.footnote).foregroundStyle(Theme.success)
          }
        }
        Spacer(minLength: 0)
        if waiting == model.id {
          ProgressView().controlSize(.small)
        } else if model.id == modelId {
          Image(systemName: "checkmark").font(.body.weight(.medium))
        }
      }
      .padding(.horizontal, 16)
      .padding(.vertical, 12)
      .contentShape(.rect)
    }
    .buttonStyle(.plain)
    .accessibilityAddTraits(model.id == modelId ? .isSelected : [])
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
