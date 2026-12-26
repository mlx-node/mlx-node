#if os(macOS)
  import AppKit

  /// "Open in Legato" in the Services menu of other apps. It needs no permission. The `Info.plist` of the app has the
  /// item:
  ///
  ///     NSServices = ({
  ///       NSMessage = openInLegato; NSPortName = <the name of the app>;
  ///       NSMenuItem = { default = "Open in Legato"; };
  ///       NSSendTypes = ("public.utf8-plain-text"); NSRequiredContext = {};
  ///     })
  ///
  /// Without `NSRequiredContext` the item stays hidden. It has no return type, or the other app would wait for an
  /// answer.
  @MainActor
  public final class ServicesProvider: NSObject {
    private let action: (DeskText) -> Void
    init(silently action: @escaping (DeskText) -> Void) { self.action = action }

    /// Keep it as long as the app runs. Call it before the end of `applicationDidFinishLaunching`: the service that
    /// started the app waits for it.
    public convenience init(_ action: @escaping (DeskText) -> Void) {
      self.init(silently: action)
      NSApplication.shared.servicesProvider = self
      NSUpdateDynamicServices()
    }

    // The name is `NSMessage` with the two parts that the system adds.
    @objc(openInLegato:userData:error:)
    func openInLegato(
      _ board: NSPasteboard, userData: String?, error: AutoreleasingUnsafeMutablePointer<NSString>?
    ) {
      guard let text = board.string(forType: .string), text.contains(where: { !$0.isWhitespace }) else {
        error?.pointee = "There is no text in the selection."
        return
      }
      action(DeskText(text: text, way: .service, app: SourceApp.inFront))
    }
  }

  extension SourceApp {
    @MainActor static var inFront: SourceApp? { NSWorkspace.shared.frontmostApplication.map(SourceApp.init) }

    init(_ app: NSRunningApplication) {
      self.init(
        bundleId: app.bundleIdentifier ?? "", name: app.localizedName ?? app.bundleIdentifier ?? "This app",
        pid: app.processIdentifier)
    }
  }
#endif
