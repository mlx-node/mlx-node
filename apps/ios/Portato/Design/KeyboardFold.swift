import SwiftUI

extension View {
  /// A tap outside the field folds the keyboard, on each page and each sheet of the window.
  func foldsKeyboard() -> some View { background(FoldAnchor()) }

  /// A tap in here keeps the keyboard, for example on a button of the message box.
  func keepsKeyboard() -> some View { background(KeepAnchor()) }
}

private struct KeepAnchor: UIViewRepresentable {
  final class Area: UIView {
    static let all = NSHashTable<Area>.weakObjects()
  }

  func makeUIView(context: Context) -> Area {
    let area = Area()
    area.isUserInteractionEnabled = false
    Area.all.add(area)
    return area
  }

  func updateUIView(_ area: Area, context: Context) {}
}

/// The tap is on the window, because a tap on a SwiftUI view stops at the title bar and at each sheet.
private struct FoldAnchor: UIViewRepresentable {
  func makeUIView(context: Context) -> Anchor { Anchor() }
  func updateUIView(_ anchor: Anchor, context: Context) {}

  final class Anchor: UIView, UIGestureRecognizerDelegate {
    private let tap = UITapGestureRecognizer()
    private weak var field: UIView?

    init() {
      super.init(frame: .zero)
      isUserInteractionEnabled = false
      tap.cancelsTouchesInView = false
      tap.delaysTouchesEnded = false
      tap.delegate = self
      tap.addTarget(self, action: #selector(fold))
    }

    required init?(coder: NSCoder) { nil }

    override func didMoveToWindow() {
      tap.view?.removeGestureRecognizer(tap)
      window?.addGestureRecognizer(tap)
    }

    /// Only the field of the start of the tap: the button under the tap can give the keyboard to another one.
    @objc private func fold() { field?.resignFirstResponder() }

    func gestureRecognizer(_ recognizer: UIGestureRecognizer, shouldReceive touch: UITouch) -> Bool {
      field = nil
      guard let window, let field = Keyboard.field(in: window), let touched = touch.view, let page = page(of: touched),
        !isEditable(touched)
      else { return false }
      let beside = field.bounds.insetBy(dx: -16, dy: -16)
      guard !beside.contains(touch.location(in: field)) else { return false }
      let isKept = KeepAnchor.Area.all.allObjects.contains {
        $0.isDescendant(of: page) && $0.bounds.contains(touch.location(in: $0))
      }
      guard !isKept else { return false }
      self.field = field
      return true
    }

    func gestureRecognizer(
      _ recognizer: UIGestureRecognizer, shouldRecognizeSimultaneouslyWith other: UIGestureRecognizer
    ) -> Bool { true }

    /// The page or the sheet with `view`. None for an alert, and none for a menu or Paste, which are beside the pages.
    private func page(of view: UIView) -> UIView? {
      var controller = window?.rootViewController
      while let now = controller {
        if !(now is UIAlertController), let page = now.viewIfLoaded, view.isDescendant(of: page) { return page }
        controller = now.presentedViewController
      }
      return nil
    }

    private func isEditable(_ view: UIView) -> Bool {
      var view: UIView? = view
      while let now = view {
        if now is UITextField || (now as? UITextView)?.isEditable == true { return true }
        view = now.superview
      }
      return false
    }
  }
}
