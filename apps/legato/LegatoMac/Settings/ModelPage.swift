import LegatoKit
import PortatoKit
import SwiftUI

/// Who does the work: a computer of the person, or a company with the person's own key.
struct ModelPage: View {
  var body: some View {
    SettingsPageBody(intro: "This model translates, explains and rewrites your texts. You can change it at any time.") {
      ModelChooser()
    }
  }
}

/// The sources, for the settings and for the first run.
struct ModelChooser: View {
  @Environment(DeskModel.self) private var app
  @State private var isPairing = false
  @State private var asking: Provider?
  /// The company whose details are open.
  @State private var open: Provider?
  @Environment(PortatoWatch.self) private var portato

  /// Another computer, a new pairing and an engine that started have other models.
  private struct Computer: Hashable {
    var id: String?
    var pairedAt: Date?
    var isReady: Bool
  }

  var body: some View {
    let hosts = app.vault.hosts
    RowGroup("On your own computer") {
      ThisMacRow()
      ForEach(hosts) { host in
        RowLine()
        ComputerRow(host: host)
      }
      RowLine()
      ButtonRow("Pair another computer", symbol: "plus") { isPairing = true }
      if app.settings.provider == .portato {
        RowLine()
        ModelMenuRow(title: "Model", detail: Self.modelNote, provider: .portato, path: \.rewrite)
          .id(Computer(id: app.settings.hostId, pairedAt: picked(in: hosts)?.pairedAt, isReady: portato.isReady))
      }
    } note: {
      Text("Legato has Engine only access to a paired computer: the models, and nothing else.")
    }
    RowGroup("With your own API key") {
      ForEach(Provider.allCases.filter(\.needsKey)) { provider in
        if provider != .claude { RowLine() }
        CompanyRow(provider: provider, isOpen: open == provider) {
          open = open == provider ? nil : provider
        } ask: {
          asking = provider
        }
      }
    } note: {
      Text("You pay the company for what you use. A key is a long password that you get on its website.")
    }
    .motion(Motion.smooth, value: open)
    .sheet(isPresented: $isPairing) { PairSheet(vault: app.vault, paired: app.paired) }
    .sheet(item: $asking) { provider in ConsentSheet(provider: provider) { app.pick(.company(provider)) } }
  }

  private func picked(in hosts: [SavedHost]) -> SavedHost? { hosts.first { $0.id == app.settings.hostId } }

  private static let modelNote = "Another model than the one that runs there takes a while to load."
}

/// The round mark, the name and one line, which together pick a source.
struct SourceButton: View {
  let title: String
  let detail: String
  var tone = Tone.neutral
  let isPicked: Bool
  let pick: () -> Void

  var body: some View {
    Button(action: pick) {
      HStack(alignment: .firstTextBaseline, spacing: 10) {
        Image(systemName: isPicked ? "largecircle.fill.circle" : "circle").iconColumn(18)
          .contentTransition(.symbolEffect(.replace))
          .foregroundStyle(isPicked ? Theme.foreground : Theme.tertiary)
        VStack(alignment: .leading, spacing: 2) {
          Text(title).font(.ui(.callout, .medium))
          Text(detail).font(.ui(.footnote)).foregroundStyle(tone.color)
        }
        .multilineTextAlignment(.leading)
        .fixedSize(horizontal: false, vertical: true)
      }
      .frame(maxWidth: .infinity, alignment: .leading)
      .padding(.leading, 14)
      .padding(.vertical, 10)
      .contentShape(.rect)
    }
    .buttonStyle(.plain)
    .motion(Motion.press, value: isPicked)
    .accessibilityAddTraits(isPicked ? .isSelected : [])
  }
}

private struct ThisMacRow: View {
  @Environment(DeskModel.self) private var app
  @Environment(PortatoWatch.self) private var portato
  @Environment(\.openURL) private var openURL

  var body: some View {
    let badge = portato.badge
    HStack(spacing: 10) {
      SourceButton(title: "Portato on this Mac", detail: portato.detail, isPicked: app.source == .thisMac) {
        app.pick(.thisMac)
      }
      StateBadge(text: badge.text, tone: badge.tone, isLive: portato.isOpening).fixedSize()
      if !portato.isOpening {
        Group {
          switch portato.state {
          case .missing:
            Button("Get Portato") { if let page = PortatoWatch.website { openURL(page) } }
          case .closed, .engineOff: Button("Open Portato", action: portato.open)
          case .ready: EmptyView()
          }
        }
        .buttonStyle(.portato(.secondary, wide: false, scales: true))
        .fixedSize()
      }
    }
    .padding(.trailing, 10)
    .motion(Motion.fast, value: portato.state)
    .motion(Motion.fast, value: portato.isOpening)
  }
}

private struct ComputerRow: View {
  let host: SavedHost
  @Environment(DeskModel.self) private var app
  @State private var isForgetting = false

  private var isPicked: Bool { app.source == .paired(host.id) }

  var body: some View {
    let day = host.pairedAt.formatted(.dateTime.day().month(.wide))
    HStack(spacing: 4) {
      SourceButton(
        title: host.name, detail: "\(ComputerKind.name(host.deviceKind)), paired \(day)", isPicked: isPicked
      ) { app.pick(.paired(host.id)) }
      Button("Forget") { isForgetting = true }
        .buttonStyle(.portato(.plain, wide: false, scales: true))
        .accessibilityLabel("Forget \(host.name)")
    }
    .padding(.trailing, 6)
    .alert("Forget \(host.name)?", isPresented: $isForgetting) {
      Button("Forget", role: .destructive) { app.forget(host) }
      Button("Cancel", role: .cancel) {}
    } message: {
      Text(
        isPicked
          ? "Legato loses access until you pair again. It uses Portato on this Mac from now on."
          : "Legato loses access until you pair again.")
    }
  }
}

/// A menu with the models of a provider, as it names them now.
struct ModelMenuRow: View {
  let title: String
  var detail: String?
  let provider: Provider
  let path: WritableKeyPath<ModelChoice, String?>
  @Environment(DeskModel.self) private var app
  @State private var models: [ModelInfo] = []
  @State private var problem: WritingProblem?

  private var isForChecks: Bool { path == \.check }
  private var picked: Binding<String?> {
    Binding {
      app.settings.choice(for: provider)[keyPath: path]
    } set: {
      app.setModel($0, path, of: provider)
      // One computer has one model in it, so a check uses the same one.
      if provider == .portato { app.setModel($0, \.check, of: provider) }
    }
  }

  var body: some View {
    let standard = models.first { isForChecks ? $0.isDefaultForChecks : $0.isDefaultForRewrites }
    VStack(alignment: .leading, spacing: 0) {
      SettingRow(title: title, detail: detail) {
        ChoiceMenu(title: title, value: name(picked.wrappedValue, standard), picked: picked) {
          Text(provider == .portato ? "The one that runs there" : standard.map { "Default, \($0.name)" } ?? "Default")
            .tag(String?.none)
          Divider()
          ForEach(models) { model in
            Text([full(model), model.detail.lowercased()].filter { !$0.isEmpty }.joined(separator: ", "))
              .tag(String?.some(model.id))
          }
          if let id = picked.wrappedValue, !models.contains(where: { $0.id == id }) {
            Text(name(id, nil)).tag(String?.some(id))
          }
        }
      }
      if let problem {
        HStack(spacing: 12) {
          ProblemLine(text: "\(problem.title). \(problem.advice)", tone: .warning)
          Button("Try again") { Task { await load() } }
            .buttonStyle(.portato(.secondary, wide: false, scales: true))
        }
        .padding([.horizontal, .bottom], 14)
      }
    }
    .task { await load() }
  }

  private func full(_ model: ModelInfo) -> String { model.build.map { "\(model.name), \($0)" } ?? model.name }

  private func name(_ id: String?, _ standard: ModelInfo?) -> String {
    guard let id else { return provider == .portato ? "The one that runs there" : standard?.name ?? "Default" }
    return models.first { $0.id == id }.map(full) ?? app.engine.source(of: EnginePick(provider: provider, model: id))?.model
      ?? id
  }

  private func load() async {
    do {
      models = try await app.engine.models(of: provider)
      problem = nil
    } catch {
      // A computer that is not open says so in its own row.
      let now = WritingProblem(error)
      if !Task.isCancelled { problem = now.isOnThisMac || now == .notSetUp ? nil : now }
    }
  }
}
