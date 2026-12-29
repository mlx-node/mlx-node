import LegatoKit
import SwiftUI

/// The models that answer beside the first one.
struct ComparePage: View {
  @Environment(DeskModel.self) private var app
  @State private var models: [Provider: [ModelInfo]] = [:]
  @State private var asking: Asking?

  /// A model that waits for the OK of its company.
  private struct Asking: Identifiable {
    let pick: EnginePick
    var id: String { pick.id }
  }

  private var picks: [EnginePick] { app.settings.mac.comparesWith }
  private var isFull: Bool { picks.count >= DeskModel.mostCompared }

  var body: some View {
    @Bindable var app = app
    SettingsPageBody(
      intro:
        "Ask up to three more models at once. Each answer has its own Copy and Replace."
    ) {
      RowGroup {
        SwitchRow(
          title: "Compare each answer", detail: "You can also start a comparison in the panel, for one text.",
          isOn: $app.settings.mac.compares)
      }
      RowGroup("Models") {
        FirstModelRow()
        ForEach(picks) { pick in
          RowLine()
          PickRow(pick: pick, name: name(pick)) { app.settings.mac.comparesWith.removeAll { $0 == pick } }
            .transition(.opacity)
        }
        if !isFull {
          RowLine()
          AddRow(models: models, add: add).transition(.opacity)
        }
      } note: {
        Text(
          isFull
            ? "Three is the most. Remove one to add another."
            : "Every model gets the text, and each company counts it on your account.")
      }
      MissingModels()
    }
    .motion(Motion.smooth, value: picks)
    .task(id: ready) { await load() }
    .sheet(item: $asking) { asking in ConsentSheet(provider: asking.pick.provider) { app.compare(with: asking.pick) } }
  }

  /// The companies that can say their models.
  private var ready: [Provider] {
    Provider.allCases.filter { $0.needsKey ? app.keys.has($0) : app.settings.provider != .portato }
  }

  private func name(_ pick: EnginePick) -> String {
    if let model = models[pick.provider]?.first(where: { $0.id == pick.model }) { return model.name }
    return app.engine.source(of: pick)?.model ?? pick.model ?? pick.provider.name
  }

  private func add(_ pick: EnginePick) {
    if app.isAllowed(pick.provider) { app.compare(with: pick) } else { asking = Asking(pick: pick) }
  }

  private func load() async {
    for provider in ready where provider.needsKey && models[provider] == nil {
      // A company that does not answer keeps its default model in the menu.
      if let list = try? await app.engine.models(of: provider) { models[provider] = list }
    }
  }
}

/// Who answers first, so that the list says all that gets the text.
private struct FirstModelRow: View {
  @Environment(DeskModel.self) private var app

  var body: some View {
    let source = app.engine.source(of: nil)
    SettingRow(
      title: source?.model ?? source?.provider.name ?? "No model yet",
      detail: source == nil ? "Pick one on the page Model." : "Answers first"
    ) { PageLink(title: source == nil ? "Pick a model" : "Change", page: .model) }
  }
}

private struct PickRow: View {
  let pick: EnginePick
  let name: String
  let remove: () -> Void
  @Environment(DeskModel.self) private var app
  @Environment(PortatoWatch.self) private var portato

  var body: some View {
    let problem = app.problem(of: pick, portato)
    HStack(spacing: 12) {
      LegatoIcon(pick.provider == .portato ? "desktopcomputer" : "cloud").foregroundStyle(Theme.secondary)
      VStack(alignment: .leading, spacing: 2) {
        Text(name)
        Text(problem.map { "\($0.title). \($0.advice)" } ?? pick.provider.name).font(.ui(.footnote))
          .foregroundStyle(problem == nil ? Theme.secondary : Theme.warning)
      }
      .fixedSize(horizontal: false, vertical: true)
      .frame(maxWidth: .infinity, alignment: .leading)
      IconButton("Remove \(name)", icon: "xmark", action: remove)
        .environment(\.markSize, 14).foregroundStyle(Theme.tertiary)
    }
    .padding(.trailing, -6)
    .row()
  }
}

private struct AddRow: View {
  let models: [Provider: [ModelInfo]]
  let add: (EnginePick) -> Void
  @Environment(DeskModel.self) private var app

  var body: some View {
    let hasKey = Provider.allCases.contains { $0.needsKey && app.keys.has($0) }
    SettingRow(title: "Another model") {
      SelectField(title: "Add a model", value: "Add a model", search: "Find a model", groups: groups)
        .disabled(!hasKey && app.settings.provider == .portato)
    }
  }

  private func groups() -> [MenuGroup] {
    let computer = MenuGroup("Your own computer", [row(EnginePick(provider: .portato), "The model that runs there")])
    let companies = Provider.allCases.filter { $0.needsKey && app.keys.has($0) }.map { provider in
      MenuGroup(
        provider.name,
        models[provider]?.map { row(EnginePick(provider: provider, model: $0.id), $0.name, note: $0.detail) }
          ?? [row(EnginePick(provider: provider), "Its default model")])
    }
    return (app.settings.provider == .portato ? [] : [computer]) + companies
  }

  /// A model that answers already is there, and cannot be added again.
  private func row(_ pick: EnginePick, _ name: String, note: String = "") -> MenuRow {
    MenuRow(
      id: pick.id, title: name, note: note.isEmpty ? nil : note,
      isOn: !app.isFirst(pick) && !app.settings.mac.comparesWith.contains(pick), also: pick.provider.name
    ) { add(pick) }
  }
}

/// The companies without a key, when there is nothing else to compare with.
private struct MissingModels: View {
  @Environment(DeskModel.self) private var app

  var body: some View {
    let missing = Provider.allCases.filter { $0.needsKey && !app.keys.has($0) }
    if !missing.isEmpty {
      RowGroup {
        SettingRow(
          title: "More models",
          detail: "\(missing.map(\.name).formatted(.list(type: .and).locale(Locale(identifier: "en")))) "
            + (missing.count == 1 ? "needs a key of its own." : "each need a key of their own.")
        ) { PageLink(title: "Add a key", page: .model) }
      }
    }
  }
}
