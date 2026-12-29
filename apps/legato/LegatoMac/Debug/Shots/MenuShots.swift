#if DEBUG
  import LegatoDesk
  import LegatoKit
  import SwiftUI

  extension Shot {
    static var menu: [Shot] {
      return [
        menu("menu-actions", MenuModel(title: "Action", groups: actions)) { $0.point(at: "shorten") },
        Shot("menu-over-panel", ground: .none, size: CGSize(width: 520, height: 560), wait: .milliseconds(700)) {
          MenuOverPanel()
        },
        menu("menu-languages", MenuModel(title: "Into", groups: languages, prompt: "Find a language")) {
          $0.point(at: "de")
        },
        menu("menu-languages-search", MenuModel(title: "Into", groups: languages, prompt: "Find a language")) {
          $0.query = "an"
        },
        menu("menu-languages-none", MenuModel(title: "Into", groups: languages, prompt: "Find a language")) {
          $0.query = "xyz"
        },
        Shot("menu-right-to-left", ground: .raised(MenuList.radius)) {
          MenuList(model: MenuModel(title: "Action", groups: actions), least: 180) { _ in }
            .environment(\.layoutDirection, .rightToLeft)
        },
        menu("menu-notes", MenuModel(title: "Model", groups: notes)) { $0.point(at: "two") },
        Shot("focus-ring") { RingSheet() },
      ]
    }

    private static func menu(_ name: String, _ model: MenuModel, change: @escaping (MenuModel) -> Void) -> Shot {
      Shot(name, ground: .raised(MenuList.radius)) {
        MenuList(model: model, least: 180, room: MenuRoom(most: 420)) { _ in }.onAppear { change(model) }
      }
    }

    fileprivate static var actions: [MenuGroup] {
      let all = ActionChoice.all(Demo.app(pace: .zero).settings)
      let rows = all.enumerated().map { place, choice in
        MenuRow(
          id: choice.id, title: choice.name, icon: choice.symbol, tone: choice.tone,
          keys: place < 9 ? "⌘\(place + 1)" : nil, isPicked: choice.id == "improve") {}
      }
      return [
        MenuGroup(Array(rows.prefix(4))), MenuGroup(Array(rows.dropFirst(4))),
        MenuGroup([MenuRow(id: "settings", title: "Change the actions", icon: "slider.horizontal.3") {}]),
      ]
    }

    private static var languages: [MenuGroup] {
      let row = { (tag: String, name: String) in MenuRow(id: tag, title: name, isPicked: tag == "ja") {} }
      let recent = ["ja", "de", "zh-Hans"]
      return [
        MenuGroup(recent.map { row($0, Languages.englishName($0)) }),
        MenuGroup(LanguageChoices.all.filter { !recent.contains($0.tag) }.map { row($0.tag, $0.name) }),
      ]
    }

    private static var notes: [MenuGroup] {
      [
        MenuGroup(
          "On this Mac",
          [
            MenuRow(
              id: "one", title: "Qwen 4 35B-A3B", note: "In memory now", icon: "desktopcomputer", isPicked: true) {},
            MenuRow(id: "two", title: "Muse Glimmer", note: "Starts in about a minute", icon: "desktopcomputer") {},
          ]),
        MenuGroup(
          "With a key",
          [
            MenuRow(id: "three", title: "Claude Sonnet 5.6", icon: "cloud") {},
            MenuRow(id: "four", title: "Remove the key", icon: "trash", tone: .danger, isOn: false) {},
          ]),
      ]
    }
  }

  /// The menu at the place that its window gives it.
  private struct MenuOverPanel: View {
    @Environment(DeskModel.self) private var app
    @State private var model: PanelModel?
    @State private var menu = MenuModel(title: "Action", groups: Shot.actions)

    var body: some View {
      ZStack(alignment: .topLeading) {
        Theme.background
        Group {
          if let model { PanelView(model: model, bounds: PanelBounds()) {}.raised(radius: PanelView.radius) }
          MenuList(model: menu, least: 180) { _ in }.fixedSize().raised(radius: MenuList.radius)
            .shadow(color: .black.opacity(0.3), radius: 18, y: 8)
            .offset(x: 8, y: 44)
        }
        .padding(40)
      }
      .onAppear {
        let new = PanelModel.shot(app)
        new.open(.text(Demo.selection(), "improve"))
        model = new
        menu.point(at: "shorten")
      }
    }
  }

  /// The ring that a key brings, around each kind of control.
  private struct RingSheet: View {
    var body: some View {
      VStack(alignment: .leading, spacing: 20) {
        Button("Replace") {}.buttonStyle(.portato(wide: false)).ring(radius: 12)
        Button("Copy") {}.buttonStyle(.portato(.secondary, wide: false)).ring(radius: 12)
        GlideArea(radius: 10) { PanelIcon("Copy", icon: "square.on.square") {}.ring(radius: 10) }
        DeskMenu(title: "Action", groups: { [] }) { _ in
          HStack(spacing: 8) {
            LegatoIcon("translate", size: 17).foregroundStyle(Theme.info)
            Text("Translate").font(.ui(.body, .medium))
            MenuChevron(isOpen: false)
          }
          .padding(.horizontal, 10)
          .frame(minHeight: 32)
        }
        .ring(radius: 12)
      }
      .environment(\.controlRadius, 12)
      .padding(24)
      .background(Theme.raised)
    }
  }
#endif
