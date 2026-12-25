#if os(macOS) && DEBUG
  import AppKit
  import LegatoKit
  import Observation

  // Canned answers for previews, a demo and tests of the app. None of them asks the system for anything.

  extension SourceApp {
    public static let preview = SourceApp(bundleId: "com.example.letters", name: "Letters", pid: 0)
  }

  extension DeskText {
    public static let preview = DeskText(
      text: "Bring a warm coat, because the wind is strong on the upper deck.", way: .selection, app: .preview,
      frame: CGRect(x: 420, y: 520, width: 380, height: 20), isEditable: true)
  }

  @MainActor
  public final class PreviewSelection: SelectionSource {
    /// The next answer of ``read(isAsked:)``.
    public var answer: Result<DeskText, SelectionProblem>
    public var outcome: ReplaceOutcome
    /// What ``replace(_:with:)`` got last.
    public private(set) var replaced: String?
    public var excluded: Set<String> = []
    private var onSelect: ((DeskText) -> Void)?
    private var onEnd: (() -> Void)?
    private var onDouble: ((DeskText) -> Void)?

    public init(
      _ answer: Result<DeskText, SelectionProblem> = .success(.preview), outcome: ReplaceOutcome = .replaced
    ) {
      self.answer = answer
      self.outcome = outcome
    }

    public func read(isAsked: Bool) async throws(SelectionProblem) -> DeskText { try answer.get() }

    public func replace(_ old: DeskText, with text: String) async -> ReplaceOutcome {
      replaced = text
      return outcome
    }

    public func watch(onSelect: @escaping (DeskText) -> Void, onEnd: @escaping () -> Void) {
      self.onSelect = onSelect
      self.onEnd = onEnd
    }
    public func stopWatching() { (onSelect, onEnd) = (nil, nil) }
    public func onDoubleCopy(_ action: ((DeskText) -> Void)?) { onDouble = action }

    /// As if the person did it.
    public func select(_ text: DeskText = .preview) { onSelect?(text) }
    public func endSelection() { onEnd?() }
    public func copyTwice(_ text: String) { onDouble?(DeskText(text: text, way: .copied, app: .preview)) }
  }

  @MainActor @Observable
  public final class PreviewAccess: DeskAccess {
    public var control: ControlAccess
    /// The allowed ones for ``ControlAccess/someApps``.
    public var allowed: Set<String>
    public var hasAppList: Bool
    public var mayReadScreen: Bool

    public init(
      control: ControlAccess = .allApps, allowed: Set<String> = [], hasAppList: Bool = true, mayReadScreen: Bool = true
    ) {
      self.control = control
      self.allowed = allowed
      self.hasAppList = hasAppList
      self.mayReadScreen = mayReadScreen
    }

    public func mayControl(_ bundleId: String) -> Bool {
      control == .allApps || control == .someApps && allowed.contains(bundleId)
    }
    public func askForControl() { control = .allApps }
    public func askForControl(of bundleId: String) {
      allowed.insert(bundleId)
      if control == .none { control = .someApps }
    }
    public func askForScreen() -> Bool {
      mayReadScreen = true
      return true
    }
    public func openScreenSettings() {}
  }

  @MainActor
  public final class PreviewShortcutKeys: ShortcutKeys {
    /// Set it to see what a view does with it.
    public var problem: ShortcutProblem?
    public private(set) var keys: [ShortcutName: KeyShortcut] = [:]
    private var actions: [ShortcutName: () -> Void] = [:]
    public init(problem: ShortcutProblem? = nil) { self.problem = problem }

    public func set(
      _ keys: KeyShortcut?, for name: ShortcutName, action: @escaping () -> Void
    ) throws(ShortcutProblem) {
      if keys != nil, let problem { throw problem }
      self.keys[name] = keys
      actions[name] = keys == nil ? nil : action
    }

    public func press(_ name: ShortcutName) { actions[name]?() }
  }

  @MainActor
  public final class PreviewPictureText: PictureText {
    public var answer: Result<String, PictureProblem>
    /// Set it to see what a view does with it.
    public var displayProblem: PictureProblem?
    public init(_ answer: Result<String, PictureProblem> = .success("Mind the step\nThe upper deck closes at 21:00")) {
      self.answer = answer
    }

    /// The real displays, each with a plain picture.
    public func displays() async throws(PictureProblem) -> [DisplayPicture] {
      if let displayProblem { throw displayProblem }
      return NSScreen.screens.compactMap { screen in
        let number = screen.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber
        guard let number, let image = Self.plain(screen.frame.size) else { return nil }
        return DisplayPicture(screenId: number.uint32Value, image: image)
      }
    }
    public func text(in image: CGImage) async throws(PictureProblem) -> String { try answer.get() }
    public func text(inFile url: URL) async throws(PictureProblem) -> String { try answer.get() }

    private static func plain(_ size: CGSize) -> CGImage? {
      guard let space = CGColorSpace(name: CGColorSpace.sRGB),
        let context = CGContext(
          data: nil, width: Int(size.width), height: Int(size.height), bitsPerComponent: 8, bytesPerRow: 0,
          space: space, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
      else { return nil }
      context.setFillColor(CGColor(srgbRed: 0.78, green: 0.84, blue: 0.88, alpha: 1))
      context.fill(CGRect(origin: .zero, size: size))
      return context.makeImage()
    }
  }

  /// Makes no sound, and goes through the words at the speed of a voice.
  @MainActor @Observable
  public final class PreviewVoice: Voice {
    public private(set) var speaking: String?
    public private(set) var isWaiting = false
    public private(set) var word: NSRange?
    /// Set it before ``speak(_:language:id:)`` to see what a view does with it.
    public var problem: VoiceProblem?
    public var pace: Duration
    @ObservationIgnored private var work: Task<Void, Never>?

    public init(problem: VoiceProblem? = nil, pace: Duration = .milliseconds(300)) {
      self.problem = problem
      self.pace = pace
    }

    public func speak(_ text: String, language: String?, id: String) {
      let isSame = speaking == id
      stop()
      guard !isSame, problem == nil else { return }
      speaking = id
      isWaiting = true
      let pace = pace
      work = Task { [weak self] in
        try? await Task.sleep(for: pace)
        for part in text.split(whereSeparator: \.isWhitespace) {
          guard let self, !Task.isCancelled else { return }
          isWaiting = false
          word = NSRange(part.startIndex..<part.endIndex, in: text)
          try? await Task.sleep(for: pace)
        }
        if !Task.isCancelled { self?.stop() }
      }
    }

    /// The other voice has no problem.
    public func speak(_ text: String, language: String?, id: String, by source: VoiceSettings.Source) {
      problem = nil
      speak(text, language: language, id: id)
    }

    public func stop() {
      work?.cancel()
      work = nil
      speaking = nil
      isWaiting = false
      word = nil
    }
  }

  /// A quiet tone for each text, without a network.
  @MainActor
  public struct PreviewSpeech: SpeechSource {
    public var problem: WritingProblem?
    public init(problem: WritingProblem? = nil) { self.problem = problem }
    public var samplesPerSecond: Double { 24_000 }

    public func speech(of text: String, language: String?, voice: String) -> AsyncThrowingStream<Data, any Error> {
      AsyncThrowingStream { sink in
        if let problem { return sink.finish(throwing: problem) }
        for second in 0..<2 {
          var chunk = Data()
          for place in 0..<24_000 {
            let time = Double(second) + Double(place) / 24_000
            let sample = Int16(1500 * sin(2 * .pi * 220 * time) * min(1, 2 - time))
            withUnsafeBytes(of: sample.littleEndian) { chunk.append(contentsOf: $0) }
          }
          sink.yield(chunk)
        }
        sink.finish()
      }
    }
  }
#endif
