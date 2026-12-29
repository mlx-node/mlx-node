#if DEBUG
  import SwiftUI

  /// A view that `-shots` draws. Each part of the app has a list of its own in the folder `Shots`.
  struct Shot {
    /// What lies behind the view.
    enum Ground {
      /// The color of a window.
      case window
      /// The pill, the panel or a menu over a desktop with a text in it. The number is its corner.
      case raised(CGFloat)
      /// Nothing. The view fills the picture.
      case none
    }

    /// The name of the file.
    let name: String
    let ground: Ground
    /// The picture is as large as the view when it is nil.
    let size: CGSize?
    /// Time for the work of the view, such as an answer.
    let wait: Duration
    /// The model that the view finds in the environment.
    let app: () -> DeskModel
    let view: () -> AnyView

    init(
      _ name: String, ground: Ground = .window, size: CGSize? = nil, wait: Duration = .milliseconds(300),
      app: @escaping () -> DeskModel = { Demo.app(pace: .zero) }, @ViewBuilder view: @escaping () -> some View
    ) {
      self.name = name
      self.ground = ground
      self.size = size
      self.wait = wait
      self.app = app
      self.view = { AnyView(view()) }
    }

    static var all: [Shot] { design + pill + panel + menu + overlay + settings + setup }
  }
#endif
