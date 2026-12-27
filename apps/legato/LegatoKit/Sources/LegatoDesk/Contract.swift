#if os(macOS)
  import AppKit
  import LegatoKit

  // What the views of the Mac app know of the system. Each protocol has one real type and one for previews and tests.

  public struct SourceApp: Sendable, Hashable {
    public var bundleId: String
    public var name: String
    public var pid: pid_t
    public init(bundleId: String, name: String, pid: pid_t) {
      self.bundleId = bundleId
      self.name = name
      self.pid = pid
    }
  }

  /// A text that Legato got, and where it is from.
  public struct DeskText: Sendable, Identifiable {
    public enum Way: Sendable, Hashable { case selection, copied, service, picture, typed }

    public let id: UUID
    public var text: String
    public var way: Way
    public var app: SourceApp?
    /// The selection, in the screen coordinates of AppKit. Nil when the app does not say it.
    public var frame: CGRect?
    /// Replace can work. False also for a text that did not come from a selection.
    public var isEditable: Bool
    /// Why it cannot, although the person can change the text there: see ``SelectionProblem/clipboardNotSaved``.
    public var lacksClipboard = false

    public init(
      id: UUID = UUID(), text: String, way: Way, app: SourceApp? = nil, frame: CGRect? = nil, isEditable: Bool = false
    ) {
      self.id = id
      self.text = text
      self.way = way
      self.app = app
      self.frame = frame
      self.isEditable = isEditable
    }
  }

  public enum SelectionProblem: Error, Sendable, Equatable {
    /// Legato may control no app, or not this one.
    case noAccess(SourceApp?)
    case excluded(SourceApp)
    /// A password field, or an app that keeps its keys secret.
    case secure
    case nothingSelected
    /// More than ``DeskLimits/characters``.
    case tooLong
    /// The app does not say what is selected, and its Copy gave nothing.
    case noAnswer(SourceApp?)
    /// The text needs a Copy, but Legato could not put back what is on the clipboard now: a secret, a promise of a
    /// file, too big, or its app does not give it. So nothing was copied. Another thing on the clipboard helps.
    case clipboardNotSaved
  }

  public enum DeskLimits {
    public static let characters = 20_000
  }

  public enum ReplaceOutcome: Sendable, Equatable {
    /// The field has the new text now.
    case replaced
    /// The app got the paste. Nobody can say what it did with it.
    case pasted
    /// The selection is another one than the text that was read. Nothing was written.
    case changed
    /// The text cannot be changed there. Nothing was written.
    case refused
    /// The text needs a paste, but Legato could not put back what is on the clipboard now, for the same reasons as in
    /// ``SelectionProblem/clipboardNotSaved``. Nothing was written.
    case clipboardNotSaved
  }

  @MainActor
  public protocol SelectionSource: AnyObject {
    /// The selection of the app in front. `isAsked`: the person pressed a shortcut, so a Copy of the app may help, and
    /// the system may ask about an app that was not allowed yet.
    func read(isAsked: Bool) async throws(SelectionProblem) -> DeskText

    /// The real text for one of ``watch(onSelect:onEnd:)``, after the person asked for it (a tap on the pill), while
    /// its app still has the keys. A web page says its text without the line breaks, so the real one comes from a Copy,
    /// and ``DeskText/isEditable`` is false until then. The same text comes back when nothing is missing, and when the
    /// app copies nothing. ``DeskText/lacksClipboard`` says that no Copy was possible. ``read(isAsked:)`` with `true`
    /// does this itself.
    func complete(_ text: DeskText) async throws(SelectionProblem) -> DeskText

    /// Puts `text` in the place of `old`. The caller hides the panel, or gives up its keys, before the call.
    func replace(_ old: DeskText, with text: String) async -> ReplaceOutcome

    /// Calls `onSelect` for each new selection that a person makes in an app that Legato may read and that is not
    /// excluded, and `onEnd` when the pill has no reason to stay. Until ``stopWatching()``.
    func watch(onSelect: @escaping (DeskText) -> Void, onEnd: @escaping () -> Void)
    func stopWatching()

    /// `⌘C` twice. Nil stops it. It needs no permission. The person copied this text, so it can be longer than
    /// ``DeskLimits/characters``: look before you use it.
    func onDoubleCopy(_ action: ((DeskText) -> Void)?)

    /// The same text with its frame, and whether Replace can work, when it is what is selected in its app now. For a
    /// text of the Services menu and of ``onDoubleCopy(_:)``. An app that Legato may not control is not asked, and the
    /// text comes back as it is.
    func place(_ text: DeskText) async -> DeskText

    /// Read before each use, so a change counts at once.
    var excluded: Set<String> { get set }
  }

  extension SelectionSource {
    public func complete(_ text: DeskText) async throws(SelectionProblem) -> DeskText { text }
    public func place(_ text: DeskText) async -> DeskText { text }
  }

  /// The permissions. No value is kept: a person can change them at any time.
  @MainActor
  public protocol DeskAccess: AnyObject {
    var control: ControlAccess { get }
    func mayControl(_ bundleId: String) -> Bool
    /// The system has a list of single apps (macOS 27.3).
    var hasAppList: Bool { get }
    /// Shows the question of the system when there is one, else the page in System Settings.
    func askForControl()
    /// Asks about one app where the system can do that (macOS 27.3), else the same as ``askForControl()``.
    func askForControl(of bundleId: String)
    var mayReadScreen: Bool { get }
    /// True: the system asked, or it is allowed. False: only System Settings helps.
    func askForScreen() -> Bool
    func openScreenSettings()
  }

  extension DeskAccess {
    public func askForControl(of bundleId: String) { askForControl() }
  }

  /// `someApps`: the person allowed at least one app, or lets the system ask about it. So look at
  /// ``DeskAccess/mayControl(_:)`` for the app that you mean.
  public enum ControlAccess: Sendable, Equatable { case none, someApps, allApps }

  /// Global shortcuts. They need no permission.
  @MainActor
  public protocol ShortcutKeys: AnyObject {
    /// Nil `keys` removes it. Throws when the system or Legato uses it already.
    func set(_ keys: KeyShortcut?, for name: ShortcutName, action: @escaping () -> Void) throws(ShortcutProblem)
  }
  public enum ShortcutName: String, Sendable, CaseIterable { case open, screenText }
  public enum ShortcutProblem: Error, Sendable, Equatable {
    case usedBySystem
    case usedByLegato(ShortcutName)
    /// No Command, Control or Option in it, so typing would start it. A function key needs none.
    case needsModifier
    case failed
  }

  // MARK: Screen text

  /// One display as it looks now.
  public struct DisplayPicture: Sendable {
    public var screenId: CGDirectDisplayID
    public var image: CGImage
    public init(screenId: CGDirectDisplayID, image: CGImage) {
      self.screenId = screenId
      self.image = image
    }
  }

  public enum PictureProblem: Error, Sendable, Equatable { case noAccess, noText, notAPicture, failed }

  @MainActor
  public protocol PictureText: AnyObject {
    func displays() async throws(PictureProblem) -> [DisplayPicture]
    /// The text in the picture, in reading order. Nothing leaves the Mac.
    func text(in image: CGImage) async throws(PictureProblem) -> String
    func text(inFile url: URL) async throws(PictureProblem) -> String
  }

  // MARK: Voice

  @MainActor
  public protocol Voice: AnyObject, Observable {
    /// The id that ``speak(_:language:id:)`` got, while it speaks or waits for the first sound.
    var speaking: String? { get }
    var isWaiting: Bool { get }
    /// The word that sounds now, in UTF-16 places of the text. Nil when the voice does not say it.
    var word: NSRange? { get }
    var problem: VoiceProblem? { get }
    /// Stops what speaks now. The same `id` again only stops.
    func speak(_ text: String, language: String?, id: String)
    /// With this voice and not the one of the settings, such as the Mac voice after a ``problem`` of the natural one.
    func speak(_ text: String, language: String?, id: String, by source: VoiceSettings.Source)
    func stop()
  }

  extension Voice {
    public func speak(_ text: String, language: String?, id: String, by source: VoiceSettings.Source) {
      speak(text, language: language, id: id)
    }
  }

  /// Where the sound of a voice from the network comes from. ``MacVoice`` plays it. `NaturalVoice` of LegatoKit is one.
  @MainActor
  public protocol SpeechSource {
    var samplesPerSecond: Double { get }
    /// The sound of `text`: 16 bit, little endian, one channel, without a header. A chunk can end in the middle of a
    /// sample. Throws a ``WritingProblem``. End the task to stop it.
    func speech(of text: String, language: String?, voice: String) -> AsyncThrowingStream<Data, any Error>
  }

  public enum VoiceProblem: Error, Sendable, Equatable {
    /// The natural voice has no key, no consent, no network …
    case model(WritingProblem)
    /// The Mac has no voice for this language (its BCP 47 tag).
    case noVoice(String)
  }
#endif
