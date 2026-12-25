import LegatoKit
import SwiftUI
import UniformTypeIdentifiers

/// Shows ``TextSheet`` on the text that another app shares.
final class ActionController: UIViewController {
  private let engine = LiveWritingEngine.forExtension()

  override func viewDidLoad() {
    super.viewDidLoad()
    AppFonts.register()
    view.backgroundColor = UIColor(Theme.background)
    Task {
      let text = await sharedText()
      show(text)
    }
  }

  private func show(_ text: String) {
    let sheet = TextSheet(
      text: text, start: .check, engine: engine, store: engine.settings,
      host: TextSheetHost(
        replace: { [weak self] in self?.finish(with: $0) },
        replaceNote: "Some apps ignore Replace. It also copies the new text, so that you can paste it.",
        close: { [weak self] in self?.finish(with: nil) }))
    let page = UIHostingController(rootView: sheet)
    addChild(page)
    page.view.frame = view.bounds
    page.view.autoresizingMask = [.flexibleWidth, .flexibleHeight]
    view.addSubview(page.view)
    page.didMove(toParent: self)
  }

  /// All texts of the shared items, without their fonts and colors.
  private func sharedText() async -> String {
    var texts: [String] = []
    for item in extensionContext?.inputItems.compactMap({ $0 as? NSExtensionItem }) ?? [] {
      let count = texts.count
      for provider in item.attachments ?? [] {
        if let text = await text(of: provider) { texts.append(text) }
      }
      if texts.count == count, let text = item.attributedContentText?.string, !text.isEmpty { texts.append(text) }
    }
    return texts.joined(separator: "\n\n")
  }

  /// Safari passes its text as an archived string. `loadObject` cannot read that one, and `loadItem` can.
  private func text(of provider: NSItemProvider) async -> String? {
    guard let type = provider.registeredTypeIdentifiers.first(where: { UTType($0)?.conforms(to: .plainText) == true })
    else { return await styledText(of: provider) }
    return await withCheckedContinuation { next in
      provider.loadItem(forTypeIdentifier: type, options: nil) { item, _ in
        let text: String? =
          switch item {
          case let text as String: text
          case let text as NSAttributedString: text.string
          case let data as Data: String(data: data, encoding: .utf8)
          case let file as URL: try? String(contentsOf: file, encoding: .utf8)
          default: nil
          }
        next.resume(returning: text)
      }
    }
  }

  private func styledText(of provider: NSItemProvider) async -> String? {
    guard provider.canLoadObject(ofClass: NSAttributedString.self) else { return nil }
    return await withCheckedContinuation { next in
      _ = provider.loadObject(ofClass: NSAttributedString.self) { text, _ in
        next.resume(returning: (text as? NSAttributedString)?.string)
      }
    }
  }

  private func finish(with text: String?) {
    guard let text else {
      extensionContext?.completeRequest(returningItems: nil)
      return
    }
    // Safari and others drop what comes back, and the answer must not be lost.
    UIPasteboard.general.string = text
    let item = NSExtensionItem()
    item.attributedContentText = NSAttributedString(string: text)
    item.attachments = [NSItemProvider(item: text as NSString, typeIdentifier: UTType.plainText.identifier)]
    extensionContext?.completeRequest(returningItems: [item])
  }
}
