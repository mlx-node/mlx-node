#if DEBUG
  import LegatoDesk
  import LegatoKit
  import SwiftUI

  extension Shot {
    static var panel: [Shot] { panelAnswers + panelTexts + panelProblems }

    private static var panelAnswers: [Shot] {
      let short = Demo.selection(DeskText.preview.text)
      var locked = Demo.selection(DeskText.preview.text, isEditable: false)
      locked.lacksClipboard = true
      let sonnet = EnginePick(provider: .claude, model: "Claude Sonnet 5.6")
      let compared = {
        Demo.app(pace: .zero) {
          $0.mac.compares = true
          $0.mac.comparesWith = [sonnet, EnginePick(provider: .gemini, model: "Gemini Helium")]
        }
      }
      return [
        panel("panel-empty", .empty()), panel("panel-nothing-selected", .empty(.nothingSelected)),
        panel("panel-translate", .text(short, nil)),
        panel("panel-waits", .text(short, nil), app: { Demo.app(pace: .seconds(60)) }),
        panel("panel-open-text", .text(Demo.selection(), nil), change: { $0.isTextOpen = true }),
        panel("panel-improve", .text(Demo.selection(), "improve")),
        panel(
          "panel-changes", .text(Demo.selection(), "improve"), later: { $0.work?.answers?.main.showsChanges = true }),
        panel("panel-check", .text(Demo.selection(), ActionChoice.checkId)),
        panel("panel-check-clean", .text(short, ActionChoice.checkId)),
        panel(
          "panel-check-stopped", .text(Demo.selection(), ActionChoice.checkId),
          app: { Demo.app(pace: .seconds(60)) }, later: { $0.stop() }),
        panel("panel-compare", .text(short, nil), app: compared),
        Shot("panel-drop", ground: .raised(PanelView.radius), wait: .milliseconds(700)) {
          PanelShot(start: .text(short, nil), isTarget: true)
        },
        panel("panel-copied", .text(short, nil), later: { $0.copy() }),
        panel(
          "panel-speaks", .text(Demo.selection(), "improve"), wait: .seconds(2),
          later: { model in if let answer = model.work?.answers?.main { model.speak(answer) } }),
        panel("panel-pasted", .text(short, nil), later: { $0.replaced(short, .pasted) }),
        panel("panel-changed", .text(short, nil), later: { $0.replaced(short, .changed) }),
        panel("panel-refused", .text(short, nil), later: { $0.replaced(short, .refused) }),
        panel("panel-clipboard", .text(short, nil), later: { $0.replaced(short, .clipboardNotSaved) }),
        panel("panel-no-clipboard", .text(locked, nil)),
        panel(
          "panel-stopped", .text(Demo.selection(), "improve"), app: { Demo.app(pace: .milliseconds(40)) },
          later: { $0.stop() }),
        panel(
          "panel-stopped-early", .text(short, nil), app: { Demo.app(pace: .seconds(60)) }, later: { $0.stop() }),
        panel(
          "panel-compare-problem", .text(short, nil),
          app: { Demo.app(pace: .zero) { $0.mac.comparesWith = [EnginePick(provider: .gemini)] } },
          later: { model in
            (model.engine as? PreviewWritingEngine)?.problem = .needsConsent(.gemini)
            model.toggleCompare()
          }),
        panel(
          "panel-recent", .text(short, nil), wait: .seconds(1),
          later: { model in
            model.open(.text(Demo.selection(), "shorten"))
            Task {
              try? await Task.sleep(for: .milliseconds(100))
              model.open(.text(Demo.selection("Der Wind auf dem oberen Deck ist heute sehr stark."), "formal"))
              try? await Task.sleep(for: .milliseconds(100))
              model.page = .recent
            }
          }),
      ]
    }

    /// Texts that are hard to fit: long, in German, Chinese and Arabic, and with the largest letters.
    private static var panelTexts: [Shot] {
      let german = """
        Bitte beachten Sie die Geschwindigkeitsbegrenzungsschilder und die \
        Donaudampfschifffahrtsgesellschaftskapitänsmütze am Schiffsanlegestellenwartehäuschen.
        """
      let arabic = "الرياح قوية على السطح العلوي، لذلك أحضر معطفًا دافئًا. تغلق المقصورة في الساعة 21:00."
      let chinese = "上层甲板风很大，请带一件暖和的外套。船舱晚上九点关门，请提前十五分钟回到座位上。"
      let long = Array(repeating: PreviewWritingEngine.sampleText, count: 14).joined(separator: "\n\n")
      let large = { Demo.app(pace: .zero) { $0.mac.textSize = 6 } }
      return [
        panel("panel-german", .text(Demo.selection(german), "improve")),
        panel("panel-arabic", .text(Demo.selection(arabic), "improve")),
        panel("panel-chinese", .text(Demo.selection(chinese), "improve"), change: { $0.isTextOpen = true }),
        panel("panel-long", .text(Demo.selection(long), "improve")),
        Shot("panel-right-to-left", ground: .raised(PanelView.radius), wait: .milliseconds(700)) {
          PanelShot(start: .text(Demo.selection(arabic), nil)).environment(\.layoutDirection, .rightToLeft)
        },
        Shot("panel-check-right-to-left", ground: .raised(PanelView.radius), wait: .milliseconds(900)) {
          PanelShot(start: .text(Demo.selection(DeskText.preview.text), ActionChoice.checkId))
            .environment(\.layoutDirection, .rightToLeft)
        },
        panel("panel-large", .text(Demo.selection(german), "improve"), app: large, change: { $0.isTextOpen = true }),
        panel("panel-too-long", .empty(), change: { $0.text = String(repeating: "Bring a coat. ", count: 1600) }),
      ]
    }

    private static var panelProblems: [Shot] {
      let short = Demo.selection(DeskText.preview.text)
      let old = PreviewAccess(control: .none, hasAppList: false)
      let problems: [(String, WritingProblem)] = [
        ("setup", .notSetUp), ("consent", .needsConsent(.gemini)), ("portato-closed", .hostAway(name: "Portato")),
        ("offline", .offline), ("away", .hostAway(name: "Studio Mac")), ("credit", .noCredit(.openAI)),
        ("starting", .engineStarting(name: "this Mac")), ("declined", .declined),
      ]
      let voices: [(String, VoiceProblem)] = [
        ("", .noVoice("ja")), ("-consent", .model(.needsConsent(.gemini))), ("-key", .model(.notSetUp)),
      ]
      let portato: [(String, PortatoWatch, PanelModel.Change?)] = [
        ("missing", PortatoWatch { .missing }, nil), ("off", PortatoWatch { .engineOff }, nil),
        ("starts", PortatoWatch(isOpening: true) { .closed }, nil),
        ("other-text", PortatoWatch { .ready(by: nil) }, .text), ("other-model", PortatoWatch { .ready(by: nil) }, .model),
        ("stopped", PortatoWatch { .ready(by: nil) }, .stopped),
      ]
      let notices: [(String, PanelNotice)] = [
        ("excluded", .selection(.excluded(.preview))), ("password", .selection(.secure)),
        ("too-long", .selection(.tooLong)), ("no-answer", .selection(.noAnswer(.preview))),
        ("clipboard", .selection(.clipboardNotSaved)),
        ("no-screen", .picture(.noAccess)), ("no-text", .picture(.noText)), ("no-file", .file),
      ]
      return [
        panel("notice-no-access", .notice(.selection(.noAccess(.preview))), app: {
          Demo.app(pace: .zero, desk: Demo.parts(access: PreviewAccess(control: .someApps)))
        }),
        panel("notice-no-access-old", .notice(.selection(.noAccess(.preview))), app: {
          Demo.app(pace: .zero, desk: Demo.parts(access: old))
        }),
        panel("problem-first", .empty(), app: { Demo.app(pace: .zero, problem: .notSetUp) }),
        panel("problem-first-portato", .empty(), app: {
          Demo.app(pace: .zero, problem: .hostAway(name: "Portato"))
        }),
        panel("problem-voice-text", .text(short, nil), app: {
          Demo.app(pace: .zero, desk: Demo.parts(voice: PreviewVoice(problem: .model(.needsConsent(.gemini)))))
        }, later: { $0.speakText() }),
      ]
        + voices.map { name, problem in
          panel("problem-voice\(name)", .text(short, nil), app: {
            Demo.app(pace: .zero, desk: Demo.parts(voice: PreviewVoice(problem: problem)))
          }, later: { model in
            if let answer = model.work?.answers?.main { model.speak(answer) }
          })
        }
        + portato.map { name, watch, change in
          Shot("problem-portato-\(name)", ground: .raised(PanelView.radius)) {
            PortatoHelp(problem: .hostAway(name: "Portato"), change: { change }, watch: watch) {}
              .padding(18).frame(width: PanelView.width, alignment: .leading)
              .environment(\.controlRadius, 12)
          }
        } + problems.map { name, problem in
          panel("problem-\(name)", .text(short, nil), app: { Demo.app(pace: .zero, problem: problem) })
        } + notices.map { name, notice in panel("notice-\(name)", .notice(notice)) }
    }

    /// `later` runs when the answer is there.
    private static func panel(
      _ name: String, _ start: PanelStart, wait: Duration = .milliseconds(700),
      app: @escaping () -> DeskModel = { Demo.app(pace: .zero) }, change: @escaping (PanelModel) -> Void = { _ in },
      later: @escaping (PanelModel) -> Void = { _ in }
    ) -> Shot {
      Shot(name, ground: .raised(PanelView.radius), wait: wait, app: app) {
        PanelShot(start: start, change: change, later: later)
      }
    }
  }

  private struct PanelShot: View {
    let start: PanelStart
    var isTarget = false
    var change: (PanelModel) -> Void = { _ in }
    var later: (PanelModel) -> Void = { _ in }
    @Environment(DeskModel.self) private var app
    @State private var model: PanelModel?
    @State private var bounds = PanelBounds()

    var body: some View {
      VStack {
        if let model { PanelView(model: model, bounds: bounds) {} }
      }
      .task {
        let new = PanelModel.shot(app)
        new.open(start)
        change(new)
        model = new
        try? await Task.sleep(for: .milliseconds(150))
        bounds.isTarget = isTarget
        later(new)
      }
    }
  }
#endif
