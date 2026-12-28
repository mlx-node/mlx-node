import LegatoKit
import PortatoKit
import SwiftUI

/// Who checks and rewrites: the person's computer, or a company with the person's own key.
struct ModelPage: View {
  var body: some View {
    GroupPage(title: "Model") { ModelSources() }
  }
}

/// The model page over another page, for a person who is in the middle of a text.
struct ModelSheet: View {
  @Environment(\.dismiss) private var dismiss
  @State private var path: [SettingsRoute]

  /// `provider`: starts with the page of this source.
  init(provider: Provider?) { _path = State(initialValue: provider.map { [.provider($0)] } ?? []) }

  var body: some View {
    NavigationStack(path: $path) {
      ModelPage()
        .toolbar { ToolbarItem(placement: .topBarLeading) { close } }
        .navigationDestination(for: SettingsRoute.self) { route in
          if case .provider(let provider) = route {
            ProviderPage(provider: provider).toolbar { ToolbarItem(placement: .topBarTrailing) { close } }
          }
        }
    }
    .foregroundStyle(Theme.foreground)
    .presentationDragIndicator(.visible)
  }

  private var close: some View { Button("Close", systemImage: "xmark") { dismiss() } }
}

struct ProviderPage: View {
  let provider: Provider
  var body: some View {
    if provider == .portato { PortatoPage() } else { KeyPage(provider: provider) }
  }
}

private struct ModelSources: View {
  @Environment(AppModel.self) private var app
  @State private var asking: Provider?

  var body: some View {
    Group {
      RowGroup("On your computer") {
        SourceRow(provider: .portato) { asking = $0 }
      } note: {
        Text("Free and private. Portato runs the model on your Mac or Spark, and nothing goes to a company.")
      }
      RowGroup("With your own API key") {
        ForEach(Provider.allCases.filter(\.needsKey)) { provider in
          if provider != .claude { RowLine() }
          SourceRow(provider: provider) { asking = $0 }
        }
      } note: {
        Text("You pay the company for what you use. A key is a long password that you get on its website.")
      }
    }
    .sheet(item: $asking) { provider in ConsentPage(provider: provider) { app.pick(provider) } }
    .sensoryFeedback(.selection, trigger: app.settings.provider)
  }
}

/// One source. A tap picks one that is ready, and opens the page of one that is not.
private struct SourceRow: View {
  let provider: Provider
  let ask: (Provider) -> Void
  @Environment(AppModel.self) private var app

  private var isPicked: Bool { app.settings.provider == provider }
  private var canUse: Bool { app.canUse(provider) }
  private var state: (text: String, tone: Tone) {
    guard canUse else {
      return (provider == .portato ? "No computer paired yet" : "Needs a key", isPicked ? .warning : .neutral)
    }
    if !app.isAllowed(provider) { return ("Waits for your OK", .warning) }
    return (provider == .portato ? app.ownModel?.model ?? "" : "Key saved", .neutral)
  }
  /// The build of the model, and the computer.
  private var place: String? {
    guard provider == .portato, canUse, let host = app.host else { return nil }
    return app.ownModel?.build.map { "\($0) on \(host.name)" } ?? "On \(host.name)"
  }

  var body: some View {
    HStack(spacing: 0) {
      if canUse {
        Button {
          if app.isAllowed(provider) { app.pick(provider) } else { ask(provider) }
        } label: { words }
          .buttonStyle(.row)
          .accessibilityAddTraits(isPicked ? .isSelected : [])
        NavigationLink(value: SettingsRoute.provider(provider)) {
          Image(systemName: "info.circle").font(.ui(.body)).foregroundStyle(Theme.secondary)
            .frame(width: 52, height: 60).contentShape(.rect)
        }
        .buttonStyle(.row)
        .accessibilityLabel("Settings of \(provider.name)")
      } else {
        NavigationLink(value: SettingsRoute.provider(provider)) {
          HStack(spacing: 0) {
            words
            Image(systemName: "chevron.right").font(.ui(.footnote, .medium)).foregroundStyle(Theme.tertiary)
              .frame(width: 52).accessibilityHidden(true)
          }
          .contentShape(.rect)
        }
        .buttonStyle(.row)
      }
    }
  }

  private var words: some View {
    HStack(alignment: .firstTextBaseline, spacing: 12) {
      Image(systemName: isPicked ? "largecircle.fill.circle" : "circle").iconColumn(22)
        .contentTransition(.symbolEffect(.replace))
        .foregroundStyle(isPicked ? Theme.foreground : Theme.tertiary)
      VStack(alignment: .leading, spacing: 2) {
        Text(provider.name).font(.ui(.body, .medium))
        if !state.text.isEmpty { Text(state.text).font(.ui(.footnote)).foregroundStyle(state.tone.color) }
        if let place { Text(place).font(.ui(.footnote)).foregroundStyle(Theme.secondary) }
      }
      .multilineTextAlignment(.leading)
    }
    .padding(.vertical, 10)
    .frame(maxWidth: .infinity, minHeight: 60, alignment: .leading)
    .padding(.leading, 16)
    .contentShape(.rect)
  }
}

/// The model for checks and the one for rewrites, from the list of the provider.
struct ModelChoiceRows: View {
  let provider: Provider
  /// For a computer that forgot this device.
  var connect: (() -> Void)?
  @Environment(AppModel.self) private var app
  @State private var models: [ModelInfo] = []
  @State private var problem: WritingProblem?
  @State private var isLoading = false

  var body: some View {
    RowGroup("Model") {
      if provider == .portato {
        // One computer has one model loaded, so checks and rewrites share it.
        link("For checks and rewrites", \.check, setsBoth: true)
      } else {
        link("For checks", \.check, setsBoth: false)
        RowLine()
        link("For rewrites", \.rewrite, setsBoth: false)
      }
      if let problem {
        RowLine()
        VStack(alignment: .leading, spacing: 10) {
          ProblemLine(text: "\(problem.title). \(problem.adviceHere)", tone: .warning)
          Group {
            if case .notPaired = problem, let connect {
              Button("Connect again", action: connect)
            } else {
              Button("Try again") { Task { await load() } }
            }
          }
          .buttonStyle(.portato(.secondary, wide: false, scales: true))
        }
        .row()
      }
    } note: {
      Text(
        provider == .portato
          ? "Another model than the one that runs there takes a while to load, and the computer keeps it after."
          : "A check runs after each pause of your typing, so a fast model fits it best.")
    }
    .task(id: provider) { await load() }
  }

  private func link(_ title: String, _ path: WritableKeyPath<ModelChoice, String?>, setsBoth: Bool) -> some View {
    let picked = app.settings.choice(for: provider)[keyPath: path]
    let isForChecks = path == \.check
    return NavigationLink {
      ModelPickPage(
        title: title, provider: provider, models: models, isForChecks: isForChecks, path: path, setsBoth: setsBoth)
    } label: {
      LinkRow(title: title, value: name(picked, isForChecks: isForChecks), detail: detail(picked))
    }
    .buttonStyle(.row)
    .disabled(models.isEmpty)
  }

  private func name(_ id: String?, isForChecks: Bool) -> String {
    if let id { return models.first { $0.id == id }?.name ?? id }
    if provider == .portato { return running?.name ?? "The one that runs there" }
    let standard = models.first { isForChecks ? $0.isDefaultForChecks : $0.isDefaultForRewrites }
    return standard?.name ?? (isLoading ? "Loading" : "Default")
  }

  /// The model that answers when the person picked none.
  private var running: ModelInfo? { models.first(where: \.isDefaultForChecks) }

  private func detail(_ id: String?) -> String? {
    guard provider == .portato else { return nil }
    if let id { return models.first { $0.id == id }?.build }
    return running.map { [$0.build, "the one that runs there"].compactMap(\.self).joined(separator: ", ") }
      .map { $0.prefix(1).uppercased() + $0.dropFirst() }
  }

  private func load() async {
    isLoading = true
    defer { isLoading = false }
    do {
      models = try await app.engine.models(of: provider)
      problem = nil
    } catch {
      if !Task.isCancelled { problem = WritingProblem(error) }
    }
  }
}

private struct ModelPickPage: View {
  let title: String
  let provider: Provider
  let models: [ModelInfo]
  let isForChecks: Bool
  let path: WritableKeyPath<ModelChoice, String?>
  let setsBoth: Bool
  @Environment(AppModel.self) private var app
  @Environment(\.dismiss) private var dismiss

  private var picked: String? { app.settings.choice(for: provider)[keyPath: path] }
  private func detail(_ model: ModelInfo) -> String {
    guard let build = model.build else { return model.detail }
    return model.detail.isEmpty ? build : "\(build), \(model.detail.lowercased())"
  }
  private var runningDetail: String {
    let name = models.first(where: \.isDefaultForChecks)?.name
    return (name.map { "\($0) now. " } ?? "") + "Legato never changes the model of your computer."
  }

  var body: some View {
    GroupPage(title: title) {
      RowGroup {
        if provider == .portato {
          ChoiceRow(
            title: "The one that runs there", detail: runningDetail,
            tag: "Recommended", isPicked: picked == nil, presses: true
          ) { pick(nil) }
          RowLine()
        }
        ForEach(models) { model in
          let isDefault = provider != .portato && (isForChecks ? model.isDefaultForChecks : model.isDefaultForRewrites)
          if model.id != models.first?.id { RowLine() }
          ChoiceRow(
            title: model.name, detail: detail(model), tag: isDefault ? "Default" : nil,
            isPicked: picked == model.id || (picked == nil && isDefault), presses: true
          ) { pick(isDefault ? nil : model.id) }
        }
      }
    }
    .sensoryFeedback(.selection, trigger: picked)
  }

  private func pick(_ id: String?) {
    var choice = app.settings.choice(for: provider)
    choice[keyPath: path] = id
    if setsBoth { choice.rewrite = id }
    app.settings.models[provider.rawValue] = choice
  }
}
