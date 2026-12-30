import LegatoKeys
import LegatoKit
import SwiftUI
import UIKit

final class KeyboardController: UIInputViewController {
  private lazy var document = ProxyDocument(self)
  private lazy var model = makeModel()
  private lazy var keys = KeysView(model)
  private lazy var bar = UIHostingController(rootView: KeyboardBar(model: model))
  private var panel: UIHostingController<KeyboardPanel>?
  private var size = KeyboardSize()
  private var height: NSLayoutConstraint?
  private var barHeight: NSLayoutConstraint?
  private var isShown = false
  private var hasNames = false

  private func makeModel() -> KeyboardModel {
    let engine = LiveWritingEngine.forExtension()
    return KeyboardModel(document: document, engine: engine, store: engine.settings)
  }

  // MARK: Views

  override func loadView() {
    // The class that lets the keys click.
    let board = KeyboardBoard(frame: .zero, inputViewStyle: .default)
    board.allowsSelfSizing = true
    // iOS draws the glass behind the keyboard. It gives no touch on a pixel that is fully clear, so the gaps between
    // the keys would lose letters.
    board.backgroundColor = UIColor(white: 0.5, alpha: 0.004)
    inputView = board
  }

  override func viewDidLoad() {
    super.viewDidLoad()
    hasDictationKey = false
    keys.onGlobe = { [weak self] view, event in self?.handleInputModeList(from: view, with: event) }
    keys.onNextKeyboard = { [weak self] in self?.advanceToNextInputMode() }
    keys.onDismiss = { [weak self] in self?.dismissKeyboard() }

    bar.view.backgroundColor = .clear
    bar.safeAreaRegions = []
    addChild(bar)
    for part in [bar.view, keys].compactMap(\.self) {
      part.translatesAutoresizingMaskIntoConstraints = false
      view.addSubview(part)
    }
    bar.didMove(toParent: self)

    let height = view.heightAnchor.constraint(equalToConstant: size.height)
    // iOS has a height of its own for a moment, and two required ones would break.
    height.priority = UILayoutPriority(999)
    let barHeight = bar.view.heightAnchor.constraint(equalToConstant: size.bar)
    (self.height, self.barHeight) = (height, barHeight)
    NSLayoutConstraint.activate([
      height, barHeight,
      bar.view.topAnchor.constraint(equalTo: view.topAnchor),
      bar.view.leadingAnchor.constraint(equalTo: view.leadingAnchor),
      bar.view.trailingAnchor.constraint(equalTo: view.trailingAnchor),
      keys.topAnchor.constraint(equalTo: bar.view.bottomAnchor),
      keys.leadingAnchor.constraint(equalTo: view.leadingAnchor),
      keys.trailingAnchor.constraint(equalTo: view.trailingAnchor),
      keys.bottomAnchor.constraint(equalTo: view.bottomAnchor),
    ])
    let traits: [any UITraitDefinition.Type] = [UITraitVerticalSizeClass.self, UITraitPreferredContentSizeCategory.self]
    registerForTraitChanges(traits) { (controller: KeyboardController, _: UITraitCollection) in controller.measure() }
  }

  override func viewWillAppear(_ animated: Bool) {
    super.viewWillAppear(animated)
    measure()
    readTraits()
    model.appear(field, capitals, asksForQuotes: asksForQuotes, hasFullAccess: hasFullAccess)
    isShown = true
    if keys.bounds.width > 0 { updateProperties() }
  }

  override func viewDidAppear(_ animated: Bool) {
    super.viewDidAppear(animated)
    touchAtOnce()
    keys.wake()
    // The first frame comes before all work that can wait.
    Task { [weak self] in
      await Task.yield()
      self?.model.settle()
      await self?.readNames()
    }
  }

  override func viewDidDisappear(_ animated: Bool) {
    super.viewDidDisappear(animated)
    isShown = false
    keys.letGo()
    model.disappear()
    removePanel()
  }

  override func viewWillTransition(to size: CGSize, with coordinator: any UIViewControllerTransitionCoordinator) {
    super.viewWillTransition(to: size, with: coordinator)
    keys.letGo()
    coordinator.animate { _ in self.measure() }
  }

  override func viewWillLayoutSubviews() {
    super.viewWillLayoutSubviews()
    measure()
  }

  override func didReceiveMemoryWarning() {
    super.didReceiveMemoryWarning()
    keys.shrink()
  }

  /// Near the edge of the screen iOS waits for its own gestures before it gives a touch. A key must answer at once.
  private func touchAtOnce() {
    var next: UIView? = view
    while let now = next {
      for recognizer in now.gestureRecognizers ?? [] { recognizer.delaysTouchesBegan = false }
      next = now.superview
    }
  }

  private func measure() {
    let width = view.bounds.width > 0 ? view.bounds.width : view.window?.bounds.width ?? 0
    let screen = view.window?.windowScene?.effectiveGeometry.coordinateSpace.bounds.size ?? view.bounds.size
    let new = KeyboardSize(width: width, screen: screen, traits: traitCollection)
    guard new != size else { return }
    size = new
    height?.constant = new.height
    barHeight?.constant = new.bar
    keys.roomAbove = new.bar
    setNeedsUpdateProperties()
  }

  /// UIKit calls it again when a value of the model that it reads here changes.
  override func updateProperties() {
    super.updateProperties()
    let field = model.typingField
    let settings = model.settings.keyboard
    keys.show(
      KeysState(
        layout: KeyLayout(
          letters: model.letters, page: model.page, field: field, shape: size.shape,
          hasGlobe: model.hasGlobe, decimalSeparator: Locale.current.decimalSeparator ?? "."),
        letters: model.letters, shift: model.shift.mode, returnKey: field.returnKey, size: size,
        showsPreview: settings.showsKeyPreview))
    showPanel(model.panel != .keys)
  }

  // MARK: The panel in the place of the keys

  private func showPanel(_ isOn: Bool) {
    guard isOn != (panel != nil) else { return }
    if isOn { addPanel() } else { removePanel(isAnimated: true) }
  }

  private func addPanel() {
    // The fonts of the app cost memory, and the keys do not need them.
    AppFonts.register()
    let new = UIHostingController(rootView: KeyboardPanel(model: model))
    new.view.backgroundColor = .clear
    new.safeAreaRegions = []
    new.view.translatesAutoresizingMaskIntoConstraints = false
    addChild(new)
    view.addSubview(new.view)
    NSLayoutConstraint.activate([
      new.view.topAnchor.constraint(equalTo: keys.topAnchor),
      new.view.leadingAnchor.constraint(equalTo: keys.leadingAnchor),
      new.view.trailingAnchor.constraint(equalTo: keys.trailingAnchor),
      new.view.bottomAnchor.constraint(equalTo: keys.bottomAnchor),
    ])
    new.didMove(toParent: self)
    panel = new
    keys.letGo()
    keys.accessibilityElementsHidden = true
    view.layoutIfNeeded()
    turn(new.view, isOn: true) {}
  }

  private func removePanel(isAnimated: Bool = false) {
    guard let old = panel else { return }
    panel = nil
    keys.accessibilityElementsHidden = false
    old.willMove(toParent: nil)
    let end = {
      old.view.removeFromSuperview()
      old.removeFromParent()
    }
    guard isAnimated, isShown else {
      (keys.alpha, keys.transform) = (1, .identity)
      return end()
    }
    turn(old.view, isOn: false, end: end)
  }

  /// The keys and the panel change places: one fades while the other comes up by some points.
  private func turn(_ panel: UIView, isOn: Bool, end: @escaping () -> Void) {
    let isStill = UIAccessibility.isReduceMotionEnabled
    let away = isStill ? CGAffineTransform.identity : CGAffineTransform(translationX: 0, y: 14)
    if isOn { (panel.alpha, panel.transform) = (0, away) }
    let change = { [keys] in
      panel.alpha = isOn ? 1 : 0
      panel.transform = isOn ? .identity : away
      keys.alpha = isOn ? 0 : 1
    }
    if isStill {
      UIView.animate(withDuration: 0.15, animations: change) { _ in end() }
    } else {
      UIView.animate(Motion.snappy, changes: change, completion: end)
    }
  }

  // MARK: The text field of the app

  private var field: Field { Field(textDocumentProxy) }
  private var capitals: Capitalization { Capitalization(textDocumentProxy.autocapitalizationType) }
  private var asksForQuotes: Bool { textDocumentProxy.smartQuotesType == .yes }

  private func readTraits() {
    let isDark = textDocumentProxy.keyboardAppearance == .dark
    let style: UIUserInterfaceStyle = isDark ? .dark : .unspecified
    if view.overrideUserInterfaceStyle != style { view.overrideUserInterfaceStyle = style }
    model.hasGlobe = needsInputModeSwitchKey
  }

  override func textDidChange(_ textInput: (any UITextInput)?) {
    super.textDidChange(textInput)
    hear()
  }

  override func selectionDidChange(_ textInput: (any UITextInput)?) {
    super.selectionDidChange(textInput)
    hear()
  }

  /// The app told its text. Each time the field comes first: it can be a private one now, and then nothing reads it.
  private func hear() {
    document.hear()
    guard isShown else { return }
    readTraits()
    model.follow(field, capitals, asksForQuotes: asksForQuotes)
    model.documentChanged()
  }

  /// The names of the contacts and the text replacements of iOS Settings.
  private func readNames() async {
    guard !hasNames else { return }
    hasNames = true
    let entries = await requestSupplementaryLexicon().entries.map { ($0.userInput, $0.documentText) }
    let names = entries.filter { $0.0.lowercased() == $0.1.lowercased() }.map(\.1)
    model.learnWords(names: names, shortcuts: entries.filter { $0.0.lowercased() != $0.1.lowercased() })
  }
}

/// The view that iOS shows. It says that the keys click.
private final class KeyboardBoard: UIInputView, UIInputViewAudioFeedback {
  var enableInputClicksWhenVisible: Bool { true }
}
