import ExtensionKit
import LegatoKit
import SwiftUI
import TranslationUIProvider

@main
struct TranslateExtension: TranslationUIProviderExtension {
  init() { AppFonts.register() }

  var body: some TranslationUIProviderExtensionScene {
    TranslationUIProviderSelectedTextScene { TranslateView(context: $0) }
  }
}

private struct TranslateView: View {
  let context: any TranslationUIProviderContext
  @State private var engine = LiveWritingEngine.forExtension()

  var body: some View {
    let text = context.inputText.map { String($0.characters) } ?? ""
    TextSheet(
      text: text, start: .translate, engine: engine, store: engine.settings,
      host: TextSheetHost(
        replace: context.allowsReplacement ? { context.finish(translation: AttributedString($0)) } : nil,
        expand: context.expandSheet)
    )
    // The text can come after the first view.
    .id(text)
    .onAppear { TranslateNote.write() }
  }
}
