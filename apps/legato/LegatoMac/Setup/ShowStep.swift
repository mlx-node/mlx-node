import LegatoDesk
import LegatoKit
import SwiftUI

/// What Legato does, played with the real pill and the real panel. Each example plays once, and then the person picks.
struct ShowStep: View {
  /// A picture shows the end of an example at once.
  var still: Show?
  @Environment(DeskModel.self) private var app
  @Environment(\.accessibilityReduceMotion) private var reduce
  @State private var film: ShowFilm?

  var body: some View {
    VStack(alignment: .leading, spacing: 20) {
      SetupTitle(
        title: "Select text, and pick what you need",
        text: "Legato translates, explains and rewrites text in the apps that you use.")
      if let film {
        ShowStage(film: film)
        ShowPicker(film: film)
      }
    }
    .task {
      let film = film ?? ShowFilm(of: app, isCalm: reduce || still != nil)
      self.film = film
      if let still { film.showEnd(of: still) } else { film.play(.translate, goesOn: true) }
    }
    .onDisappear { film?.stop() }
  }
}

/// The steps of an example, one after the other.
@MainActor @Observable
final class ShowFilm {
  enum Phase: Int { case text, selected, pill, click, panel }

  private(set) var show = Show.translate
  private(set) var phase = Phase.text
  let app: DeskModel
  let panel: PanelModel
  let bounds = PanelBounds()
  let isGerman: Bool
  @ObservationIgnored private let isCalm: Bool
  @ObservationIgnored private var work: Task<Void, Never>?

  init(of app: DeskModel, isCalm: Bool) {
    let isGerman = Locale.preferredLanguages.first?.hasPrefix("de") == true
    (self.isGerman, self.isCalm) = (isGerman, isCalm)
    let own = app.show(isGerman: isGerman, pace: isCalm ? .zero : .milliseconds(55))
    self.app = own
    panel = PanelModel(store: own.store, engine: own.engine, pictures: own.desk.pictures, voice: own.desk.voice)
    bounds.most = ShowStage.panelHeight
  }

  var text: String { show.text(isGerman: isGerman) }
  var answer: String { show.answer(isGerman: isGerman) }

  /// `goesOn`: the next example comes by itself.
  func play(_ show: Show, goesOn: Bool = false) {
    stop()
    panel.close()
    (self.show, phase) = (show, .text)
    work = Task { [weak self] in
      let steps: [(Phase, Double)] = [(.selected, 0.7), (.pill, 0.5), (.click, 1), (.panel, 0.7)]
      for (phase, wait) in steps {
        try? await Task.sleep(for: .seconds(wait))
        guard !Task.isCancelled, let self else { return }
        if phase == .panel { open() }
        self.phase = phase
      }
      guard goesOn, let next = Show.allCases.drop(while: { $0 != show }).dropFirst().first else { return }
      try? await Task.sleep(for: .seconds(6))
      if !Task.isCancelled { self?.play(next, goesOn: true) }
    }
  }

  func showEnd(of show: Show) {
    self.show = show
    open()
    phase = .panel
  }

  func stop() { work?.cancel() }

  private func open() {
    let text = DeskText(
      text: text, way: .selection, app: SourceApp(bundleId: "", name: "Letters", pid: 0), isEditable: true)
    panel.open(.text(text, show.action.rawValue))
  }
}

private struct ShowPicker: View {
  let film: ShowFilm

  var body: some View {
    HStack(spacing: 12) {
      Segments(
        title: "Example", choices: Show.allCases.map { ($0, $0.name) },
        picked: Binding {
          film.show
        } set: {
          film.play($0)
        })
      Spacer(minLength: 0)
      Button("Play again") { film.play(film.show) }
        .buttonStyle(.portato(.plain, wide: false, scales: true))
        .disabled(film.phase != .panel)
    }
    .padding(.horizontal, 4)
  }
}

/// A text of another app, and Legato over it. Nothing in it can be clicked: it is an example.
private struct ShowStage: View {
  static let height: CGFloat = 356
  static let panelHeight: CGFloat = 286

  let film: ShowFilm
  @State private var pill = CGSize.zero
  @State private var textHeight = 18.0
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    let phase = film.phase
    ZStack(alignment: .topLeading) {
      // The text of the example stands in a letter, and what is around it does not matter.
      VStack(alignment: .leading, spacing: 12) {
        ShowText(text: film.text, isSelected: phase != .text)
          .onGeometryChange(for: Double.self) {
            $0.size.height
          } action: {
            textHeight = $0
          }
        ForEach([0.92, 0.97, 0.6, 0.94, 0.88, 0.95, 0.4], id: \.self) { part in
          Capsule().fill(Theme.border).frame(height: 7).containerRelativeFrame(.horizontal) { width, _ in
            width * part * 0.8
          }
        }
      }
      .padding(.top, 24)
      .padding(.leading, 28)
      if phase == .pill || phase == .click {
        FloatingGround(radius: PillView.radius) { PillView { _ in } }
          .onGeometryChange(for: CGSize.self) {
            $0.size
          } action: {
            pill = $0
          }
          .scaleEffect(phase == .click && !reduce ? 0.985 : 1)
          .transition(.pill)
          .offset(x: 28, y: top)
      }
      if phase == .panel {
        FloatingGround(radius: PanelView.radius) {
          PanelView(model: film.panel, bounds: film.bounds, close: {})
        }
        .transition(reduce ? .opacity : .scale(scale: 0.97, anchor: .topLeading).combined(with: .opacity))
        .offset(x: 28, y: top)
      }
      if phase == .pill || phase == .click {
        Image(systemName: "cursorarrow").font(.system(size: 17, weight: .medium)).foregroundStyle(Theme.foreground)
          .shadow(color: Theme.background, radius: 1)
          .scaleEffect(phase == .click ? 0.9 : 1)
          .offset(pointer)
          .transition(reduce ? .opacity : .offset(x: 90, y: 110).combined(with: .opacity))
      }
    }
    .frame(maxWidth: .infinity, minHeight: Self.height, maxHeight: Self.height, alignment: .topLeading)
    .background(Theme.muted)
    .clipShape(.rect(cornerRadius: Theme.cardRadius, style: .continuous))
    .motion(phase == .panel ? Motion.reveal : phase == .pill ? Motion.smooth : Motion.fast, value: phase)
    .environment(film.app)
    .allowsHitTesting(false)
    .accessibilityElement(children: .ignore)
    .accessibilityLabel("An example of \(film.show.name)")
    .accessibilityValue("The text “\(film.text)” is selected. The answer is “\(film.answer)”.")
  }

  /// Under the text.
  private var top: CGFloat { 34 + textHeight }

  /// On the place of the action in the pill.
  private var pointer: CGSize {
    let place = CGFloat(Show.allCases.firstIndex(of: film.show) ?? 0)
    return CGSize(width: 28 + pill.width * (0.18 + place * 0.29), height: top + pill.height * 0.55)
  }
}

private struct ShowText: View {
  let text: String
  let isSelected: Bool

  var body: some View {
    Text(text).font(.ui(.body))
      .fixedSize(horizontal: false, vertical: true)
      // The marking goes over the text like the one of a mouse.
      .background(alignment: .leading) {
        Theme.info.opacity(0.22).scaleEffect(x: isSelected ? 1 : 0, anchor: .leading).padding(.vertical, -1)
      }
      .motion(Motion.sweep, value: isSelected)
  }
}
