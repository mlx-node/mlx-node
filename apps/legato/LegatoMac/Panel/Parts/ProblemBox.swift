import AppKit
import LegatoKit
import SwiftUI

/// Why there is no answer, and the button that helps.
struct ProblemBox: View {
  let problem: WritingProblem
  /// The first answer. A compared one asks for the permission behind a button.
  let isMain: Bool
  /// What is not as it was at the question, so only the person starts it again.
  var change: () -> PanelModel.Change? = { nil }
  /// For Portato that is ready now, before the person started a text. Nil: ``again``.
  var ready: (() -> Void)?
  let again: () -> Void
  @Environment(DeskModel.self) private var app
  @State private var isAsking = false

  var body: some View {
    if case .needsConsent(let provider) = problem, isMain || isAsking {
      ConsentCard(provider: provider, allowed: again) {
        if isMain { app.showSettings(.model) } else { isAsking = false }
      }
    } else if isPortato {
      PortatoHelp(problem: problem, change: change, watch: app.portatoWatch(), ready: ready, again: again)
    } else {
      VStack(alignment: .leading, spacing: 10) {
        PanelProblem(title: problem.title, advice: advice, tone: tone)
        HStack(spacing: 8) {
          if case .needsConsent = problem {
            Button("Read and allow") { isAsking = true }
          } else {
            if problem != .textTooLong, problem != .notSetUp { Button("Try again", action: again) }
            if problem.isFixedInApp { Button(settings.title) { app.showSettings(settings.page) } }
          }
        }
        .buttonStyle(.portato(.secondary, wide: false, scales: true))
      }
    }
  }

  private var isPortato: Bool {
    guard problem.isOnThisMac else { return false }
    return switch problem {
    case .hostAway, .engineOff: true
    default: false
    }
  }

  private var settings: (title: String, page: SettingsPage) {
    isMain ? (problem == .notSetUp ? "Pick a model" : "Open settings", .model) : ("Pick another model", .compare)
  }

  /// The button under it does what the words of the settings ask for.
  private var advice: String {
    if case .needsConsent = problem { return "Nothing went there yet. Read first what is sent, and when." }
    return problem.advice
  }

  /// Something that the person did not do yet is no error.
  private var tone: Tone {
    switch problem {
    case .notSetUp, .needsConsent, .engineOff, .engineStarting, .noModel, .textTooLong, .declined: .warning
    default: .danger
    }
  }
}

/// What is wrong, and what helps. Without a tone, something is starting.
struct PanelProblem: View {
  let title: String
  let advice: String
  var tone: Tone? = .danger

  var body: some View {
    HStack(alignment: .firstTextBaseline, spacing: 9) {
      // The spinner has the place of the mark, so the words stay where they are when it comes.
      Image(systemName: (tone ?? .warning).mark)
        .foregroundStyle(tone?.color ?? .clear)
        .overlay { if tone == nil { Spinner() } }
        .accessibilityHidden(true)
      VStack(alignment: .leading, spacing: 3) {
        Text(title).font(.ui(.body, .medium))
        Text(advice).font(.ui(.callout)).foregroundStyle(Theme.secondary)
      }
      .fixedSize(horizontal: false, vertical: true)
      Spacer(minLength: 0)
    }
    .accessibilityElement(children: .combine)
  }
}

/// Portato on this Mac does not answer. It can be opened from here, and then the answer comes by itself. Without a
/// question there is none: a text that is half typed must not go out.
struct PortatoHelp: View {
  let problem: WritingProblem
  var change: () -> PanelModel.Change? = { nil }
  @State var watch: PortatoWatch
  /// Nil: the text has its question already.
  var ready: (() -> Void)?
  let again: () -> Void
  @Environment(DeskModel.self) private var app
  @Environment(\.openURL) private var openURL

  var body: some View {
    VStack(alignment: .leading, spacing: 10) {
      if watch.isOpening {
        PanelProblem(title: "Portato is starting", advice: "This can take a minute.\(promise)", tone: nil)
      } else {
        switch watch.state {
        case .missing:
          PanelProblem(
            title: "Portato is not on this Mac", advice: "Install it, or pick another model in the settings.",
            tone: .warning)
        case .ready:
          switch change() {
          case nil: PanelProblem(title: problem.title, advice: problem.advice)
          case .text:
            PanelProblem(
              title: "Portato is ready", advice: "Start again with the text that you changed.", tone: .success)
          case .stopped:
            PanelProblem(
              title: "Portato is ready", advice: "You stopped it. Try again when you want the answer.", tone: .success)
          case .model:
            PanelProblem(
              title: "Portato is ready", advice: "Your text would go to another model now, so nothing was sent.",
              tone: .success)
          }
        case .closed:
          PanelProblem(
            title: "Portato is not open", advice: "Your model runs in it. Legato opens it behind your windows.",
            tone: .warning)
        case .engineOff:
          PanelProblem(
            title: "The engine on this Mac is off", advice: "Start the engine in Portato.\(promise)", tone: .warning)
        }
      }
      HStack(spacing: 8) {
        switch watch.state {
        case .missing: if let site = PortatoWatch.website { Button("Get Portato") { openURL(site) } }
        case .closed, .engineOff: Button("Open Portato", action: watch.open).disabled(watch.isOpening)
        case .ready: Button("Try again", action: again)
        }
        Button("Pick another model") { app.showSettings(.model) }
      }
      .buttonStyle(.portato(.secondary, wide: false, scales: true))
    }
    .motion(Motion.standard, value: watch.state)
    .motion(Motion.standard, value: watch.isOpening)
    .task { await watch.follow() }
    .onChange(of: watch.isReady) { if watch.isReady, change() == nil { (ready ?? again)() } }
  }

  private var promise: String { ready == nil && change() == nil ? " The answer comes by itself." : "" }
}

/// Asks before the first text goes to a company: what is sent, when, and to whom.
struct ConsentCard: View {
  let provider: Provider
  let allowed: () -> Void
  var declineTitle = "Pick another model"
  let decline: () -> Void
  @Environment(DeskModel.self) private var app

  var body: some View {
    VStack(alignment: .leading, spacing: 14) {
      VStack(alignment: .leading, spacing: 3) {
        Text("May \(provider.company) get your text?").font(.display(.title3)).accessibilityAddTraits(.isHeader)
        Text("\(provider.name) needs a text to work on it.").font(.ui(.callout)).foregroundStyle(Theme.secondary)
      }
      ConsentFacts(provider: provider, isSmall: true)
      HStack(spacing: 8) {
        Button("Allow") {
          app.allow(provider)
          allowed()
        }
        .buttonStyle(.portato(wide: false, scales: true))
        Button(declineTitle, action: decline).buttonStyle(.portato(.secondary, wide: false, scales: true))
      }
    }
    .fixedSize(horizontal: false, vertical: true)
  }
}
