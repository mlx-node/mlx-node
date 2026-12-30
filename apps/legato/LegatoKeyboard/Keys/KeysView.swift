import LegatoKeys
import UIKit

/// The keys. One view follows all fingers, because buttons lose letters when two thumbs type fast.
final class KeysView: UIView {
  private let model: KeyboardModel
  /// The globe needs the touch event itself.
  var onGlobe: (UIView, UIEvent) -> Void = { _, _ in }
  /// VoiceOver taps the globe without a touch.
  var onNextKeyboard: () -> Void = {}
  var onDismiss: () -> Void = {}
  /// The bar above the keys, where a popup can go.
  var roomAbove: CGFloat = 46

  private var state = KeysState()
  private var frames: [KeyFrame] = []
  private var faces: [KeyFace] = []
  private var pictures: [KeyGlyph: CGImage] = [:]
  private var presses: [Press] = []
  /// Fingers that just left. Their keys still look pressed for a moment.
  private var leaving: [Press] = []
  /// As on the system keyboard. A fast tap is too short to be seen without it.
  private static let rest = 0.04
  private var isSliding = false
  private let feedback = UIImpactFeedbackGenerator(style: .light)
  private let tick = UISelectionFeedbackGenerator()

  init(_ model: KeyboardModel) {
    self.model = model
    super.init(frame: .zero)
    isMultipleTouchEnabled = true
    backgroundColor = .clear
    isAccessibilityElement = false
    let traits: [any UITraitDefinition.Type] = [
      UITraitUserInterfaceStyle.self, UITraitAccessibilityContrast.self, UITraitDisplayScale.self,
    ]
    registerForTraitChanges(traits) { (view: KeysView, _: UITraitCollection) in
      view.pictures = [:]
      view.paint()
    }
  }
  @available(*, unavailable) required init?(coder: NSCoder) { fatalError() }

  func show(_ new: KeysState) {
    guard new != state || frames.isEmpty else { return }
    let isSame = new.layout == state.layout && new.size == state.size
    if new.size != state.size { pictures = [:] }
    state = new
    if isSame { paint() } else { arrange() }
  }

  /// The first tap after a pause would come late without it.
  func wake() { if hasHaptics { feedback.prepare() } }

  /// Frees the pictures. They come back with the next change.
  func shrink() { pictures = [:] }

  override func layoutSubviews() {
    super.layoutSubviews()
    arrange()
  }

  // MARK: Drawing

  private func arrange() {
    guard bounds.width > 0 else { return }
    frames = state.layout.frames(in: bounds.size, metrics: state.size.metrics)
    while faces.count < frames.count {
      let new = KeyFace()
      faces.append(new)
      layer.addSublayer(new.layer)
    }
    for (index, face) in faces.enumerated() {
      face.layer.isHidden = index >= frames.count
      if index < frames.count { face.layer.frame = frames[index].face }
    }
    paint()
    accessibilityElements = frames.indices.map { KeyElement(self, $0) }
  }

  private func paint() { for index in frames.indices { paint(index) } }

  private func paint(_ index: Int) {
    let (key, face) = (frames[index].key, faces[index])
    let isPressed = (presses + leaving).contains { $0.key == key && !$0.isReleased }
    let isMain = key.action == .enter && state.returnKey != .enter
    let pressed = hasPreview && key.text != nil ? KeyColors.pressedLetter : KeyColors.pressed
    let color = isPressed ? pressed : isMain ? KeyColors.main : KeyColors.face
    face.layer.backgroundColor = color.resolvedColor(with: traitCollection).cgColor
    face.layer.cornerRadius = state.size.corner
    let hasEdge = traitCollection.accessibilityContrast == .high
    face.layer.borderWidth = hasEdge ? 1 : 0
    face.layer.borderColor = KeyColors.edge.resolvedColor(with: traitCollection).cgColor
    let ink = isMain && !isPressed ? KeyColors.mainText : KeyColors.text
    face.show(KeyGlyph.of(key, state).flatMap { picture($0, ink, keeps: ink === KeyColors.text) }, scale: scale)
  }

  /// A letter comes up over its key.
  private var hasPreview: Bool { state.showsPreview && state.size.shape == .phone }

  private var scale: CGFloat { max(1, traitCollection.displayScale) }

  private func picture(_ glyph: KeyGlyph, _ ink: UIColor, keeps: Bool = true) -> CGImage? {
    if keeps, let old = pictures[glyph] { return old }
    let new = glyph.image(ink.resolvedColor(with: traitCollection), scale: scale)
    if keeps { pictures[glyph] = new }
    return new
  }

  private func paint(_ key: Key) {
    if let index = frames.firstIndex(where: { $0.key == key }) { paint(index) }
  }

  /// The sign that a key gives now.
  private func sign(of key: Key) -> String? {
    key.text.map { state.isUpper && key.isLetter ? $0.uppercased() : $0 }
  }

  // MARK: Touches

  /// One finger on the keys.
  private final class Press {
    enum Mode { case key, pick, slide, page }
    let touch: UITouch
    /// It came down on shift, and can slide to a letter.
    let isShift: Bool
    var key: Key
    var mode = Mode.key
    /// The letter is in the text already, because the next finger came down.
    var isDone = false
    var isReleased = false
    var popup: KeyPopup?
    var timer: Task<Void, Never>?
    /// Where the last step of the cursor was.
    var slideX: CGFloat = 0
    /// The page to go back to after a slide from "123" to a sign.
    var oldPage: KeyPage?

    init(_ touch: UITouch, _ key: Key) { (self.touch, self.key, isShift) = (touch, key, key.action == .shift) }
  }

  override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {
    for press in leaving { release(press) }
    for touch in touches.sorted(by: { $0.timestamp < $1.timestamp }) {
      let point = touch.location(in: self)
      guard let index = frames.index(at: point) else { continue }
      // Two thumbs overlap. The first letter counts when the second finger comes down, so the order is right.
      for other in presses where !other.isDone && other.mode == .key {
        finish(other)
        release(other)
      }
      let press = Press(touch, frames[index].key)
      presses.append(press)
      click()
      down(press, event)
    }
  }

  override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) {
    for press in presses where touches.contains(press.touch) {
      let point = press.touch.location(in: self)
      switch press.mode {
      case .pick: if press.popup?.pick(at: point.x) == true, hasHaptics { tick.selectionChanged() }
      case .slide: slide(press, to: point)
      case .page: follow(press, to: point)
      case .key:
        if press.key.action == .globe, let event { onGlobe(self, event) }
        if press.key.text != nil, !press.isDone { follow(press, to: point) }
        // A capital for one letter: slide from shift to it.
        if press.key.action == .shift, let key = key(at: point), key.isLetter { follow(press, to: point) }
      }
    }
  }

  override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent?) {
    for press in presses where touches.contains(press.touch) {
      if press.key.action == .globe, let event { onGlobe(self, event) }
      up(press)
    }
  }

  override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent?) {
    for press in presses where touches.contains(press.touch) {
      if press.mode == .slide, !press.isDone { endSlide() }
      press.isDone = true
      if press.key.action == .globe, let event { onGlobe(self, event) }
      up(press)
    }
  }

  private func key(at point: CGPoint) -> Key? { frames.index(at: point).map { frames[$0].key } }

  private func down(_ press: Press, _ event: UIEvent?) {
    switch press.key.action {
    case .text:
      showPreview(press)
      waitForPick(press)
    case .space: after(0.38, press) { [weak self] in self?.startSlide(press) }
    case .delete:
      press.isDone = true
      model.delete()
      repeatDelete(press)
    case .shift:
      press.isDone = true
      model.tapShift(at: press.touch.timestamp)
    case .page(let page):
      press.oldPage = model.page
      press.mode = .page
      model.show(page)
    case .globe:
      press.isDone = true
      if let event { onGlobe(self, event) }
    case .enter, .dismiss: break
    }
    paint(press.key)
  }

  private func up(_ press: Press) {
    if !press.isDone { finish(press) }
    press.timer?.cancel()
    presses.removeAll { $0 === press }
    if press.isShift, !presses.contains(where: \.isShift) { model.releaseShift() }
    guard !press.isReleased else { return paint(press.key) }
    leaving.append(press)
    after(Self.rest, press) { [weak self] in self?.release(press) }
  }

  /// Does what the key says. The look of the key is the work of ``release(_:)``.
  private func finish(_ press: Press) {
    press.isDone = true
    switch press.mode {
    case .pick: if let sign = press.popup?.sign { model.type(sign, isExact: true) }
    case .slide: endSlide()
    case .page:
      // A slide from "123" to a sign types it and goes back.
      if let text = press.key.text, let old = press.oldPage {
        model.type(text)
        model.show(old)
      }
    case .key:
      switch press.key.action {
      case .text(let text): model.type(text)
      case .space: model.type(" ")
      case .enter: model.enter()
      case .dismiss: onDismiss()
      case .shift, .delete, .globe, .page: break
      }
    }
  }

  private func release(_ press: Press) {
    press.isReleased = true
    leaving.removeAll { $0 === press }
    press.timer?.cancel()
    press.popup?.layer.removeFromSuperlayer()
    press.popup = nil
    paint(press.key)
  }

  /// The finger slid to another key.
  private func follow(_ press: Press, to point: CGPoint) {
    // A thumb that rolls a little over the edge still means its key.
    let now = frames.first { $0.key == press.key }
    if now?.touch.insetBy(dx: -6, dy: -8).contains(point) == true { return }
    guard let new = key(at: point), new != press.key, new.text != nil else { return }
    let old = press.key
    press.key = new
    press.isDone = false
    press.timer?.cancel()
    paint(old)
    showPreview(press)
    paint(new)
    if press.mode == .key { waitForPick(press) }
  }

  // MARK: Long presses

  private func after(_ seconds: Double, _ press: Press, _ work: @escaping () -> Void) {
    press.timer?.cancel()
    press.timer = Task {
      try? await Task.sleep(for: .seconds(seconds))
      if !Task.isCancelled { work() }
    }
  }

  private func waitForPick(_ press: Press) {
    guard let sign = sign(of: press.key) else { return }
    let signs = Alternatives.of(sign, letters: state.letters)
    guard signs.count > 1 else { return }
    after(0.42, press) { [weak self] in
      guard let self, !press.isDone else { return }
      press.mode = .pick
      showPopup(press, signs, isPick: true)
      if hasHaptics { tick.selectionChanged() }
    }
  }

  private func repeatDelete(_ press: Press) {
    press.timer = Task { [weak self] in
      try? await Task.sleep(for: .milliseconds(450))
      let start = ContinuousClock.now
      // Only the finger ends it: some apps show no text at the start of a paragraph, and the text goes on before it.
      while !Task.isCancelled, let self {
        // The first repeat is 0.45 s after the touch.
        let isByWord = start.duration(to: .now) > .milliseconds(1050)
        if model.hasTextToDelete { click() }
        model.delete(byWord: isByWord)
        try? await Task.sleep(for: .milliseconds(isByWord ? 240 : 90))
      }
    }
  }

  private func startSlide(_ press: Press) {
    guard !press.isDone, press.mode == .key else { return }
    press.mode = .slide
    press.slideX = press.touch.location(in: self).x
    fade(true)
    if hasHaptics { feedback.impactOccurred() }
  }

  private func slide(_ press: Press, to point: CGPoint) {
    let step: CGFloat = 8.5
    let count = Int((point.x - press.slideX) / step)
    guard count != 0 else { return }
    press.slideX += CGFloat(count) * step
    model.slide(by: count)
    if hasHaptics { tick.selectionChanged() }
  }

  private func endSlide() {
    fade(false)
    model.endSlide()
  }

  /// The letters go away while the space bar moves the cursor, as on the system keyboard.
  private func fade(_ isSliding: Bool) {
    self.isSliding = isSliding
    let duration = UIAccessibility.isReduceMotionEnabled ? 0 : 0.18
    for face in faces { face.fadeGlyph(!isSliding, duration: duration) }
  }

  // MARK: The popup

  private func showPreview(_ press: Press) {
    press.popup?.layer.removeFromSuperlayer()
    press.popup = nil
    guard hasPreview, let sign = sign(of: press.key) else { return }
    showPopup(press, [sign], isPick: false)
  }

  private func showPopup(_ press: Press, _ signs: [String], isPick: Bool) {
    guard let frame = frames.first(where: { $0.key == press.key }) else { return }
    let popup = press.popup ?? KeyPopup()
    press.popup = popup
    popup.paint(traitCollection)
    let size = state.size.letter * (isPick ? 0.96 : 1.5)
    popup.show(
      signs, above: frame.face, top: 2 - roomAbove, width: bounds.width, isPick: isPick,
      image: { picture(.popup($0, $0.count > 1 ? size * 0.66 : size), KeyColors.text, keeps: false) }, scale: scale)
    layer.addSublayer(popup.layer)
  }

  // MARK: Feedback

  private var hasHaptics: Bool { model.hasFullAccess && model.settings.keyboard.haptics }

  private func click() {
    if model.settings.keyboard.clicks { UIDevice.current.playInputClick() }
    guard hasHaptics else { return }
    feedback.impactOccurred(intensity: 0.7)
    feedback.prepare()
  }

  /// Ends all touches, for example when a panel covers the keys.
  func letGo() {
    if isSliding { fade(false) }
    for press in presses + leaving {
      press.isDone = true
      release(press)
    }
    presses = []
  }

  // MARK: VoiceOver

  fileprivate func words(for index: Int) -> String {
    guard frames.indices.contains(index) else { return "" }
    let key = frames[index].key
    return switch key.action {
    case .text(let text): state.isUpper && key.isLetter ? "Capital \(text.uppercased())" : text
    case .shift: state.shift == .locked ? "Caps lock, on" : state.shift == .on ? "Shift, on" : "Shift"
    case .delete: "Delete"
    case .space: "Space"
    case .globe: "Next keyboard"
    case .dismiss: "Hide keyboard"
    case .page(let page): page == .letters ? "Letters" : page == .numbers ? "Numbers" : "Symbols"
    case .enter:
      switch state.returnKey {
      case .enter: "Return"
      case .go: "Go"
      case .search: "Search"
      case .send: "Send"
      case .done: "Done"
      case .next: "Next"
      case .join: "Join"
      case .route: "Route"
      case .continue: "Continue"
      case .call: "Emergency call"
      }
    }
  }

  fileprivate func place(of index: Int) -> CGRect { frames.indices.contains(index) ? frames[index].touch : .zero }

  fileprivate func alternatives(of index: Int) -> [String] {
    guard frames.indices.contains(index), let sign = sign(of: frames[index].key) else { return [] }
    return Array(Alternatives.of(sign, letters: state.letters).dropFirst())
  }

  fileprivate func type(exactly sign: String) { model.type(sign, isExact: true) }

  /// A double tap with VoiceOver.
  fileprivate func activate(_ index: Int) {
    guard frames.indices.contains(index) else { return }
    click()
    switch frames[index].key.action {
    case .text(let text): model.type(text)
    case .space: model.type(" ")
    case .delete: model.delete()
    case .enter: model.enter()
    case .page(let page): model.show(page)
    case .dismiss: onDismiss()
    case .shift:
      model.tapShift(at: ProcessInfo.processInfo.systemUptime)
      model.releaseShift()
    case .globe: onNextKeyboard()
    }
  }
}

private final class KeyElement: UIAccessibilityElement {
  private weak var keys: KeysView?
  private let index: Int

  init(_ keys: KeysView, _ index: Int) {
    self.keys = keys
    self.index = index
    super.init(accessibilityContainer: keys)
  }

  override var accessibilityLabel: String? {
    get { keys?.words(for: index) }
    set {}
  }
  override var accessibilityTraits: UIAccessibilityTraits {
    get { .keyboardKey }
    set {}
  }
  override var accessibilityFrameInContainerSpace: CGRect {
    get { keys?.place(of: index) ?? .zero }
    set {}
  }
  override var accessibilityCustomActions: [UIAccessibilityCustomAction]? {
    get {
      keys?.alternatives(of: index).map { sign in
        UIAccessibilityCustomAction(name: sign) { [weak keys] _ in
          keys?.type(exactly: sign)
          return true
        }
      }
    }
    set {}
  }
  override func accessibilityActivate() -> Bool {
    keys?.activate(index)
    return true
  }
}
