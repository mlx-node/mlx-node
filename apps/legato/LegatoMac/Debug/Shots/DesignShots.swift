#if DEBUG
  import SwiftUI

  extension Shot {
    static var design: [Shot] { [Shot("design") { DesignSheet() }] }
  }

  /// The type, the colors and the controls of the Mac, on one page.
  private struct DesignSheet: View {
    private let styles: [(String, Font.TextStyle)] = [
      ("Body", .body), ("Callout", .callout), ("Footnote", .footnote), ("Caption", .caption),
    ]
    private let colors = [
      Theme.foreground, Theme.secondary, Theme.tertiary, Theme.borderStrong, Theme.border, Theme.muted, Theme.success,
      Theme.warning, Theme.danger, Theme.info, Theme.violet,
    ]

    var body: some View {
      VStack(alignment: .leading, spacing: 16) {
        Text("Large title").font(.display(.largeTitle)).displayTracking(26)
        Text("Title").font(.display(.title)).displayTracking(22)
        Text("Title 3").font(.display(.title3))
        ForEach(styles, id: \.0) { name, style in
          Text("\(name): Bring a warm coat, 上のデッキは風が強い").font(.ui(style))
        }
        Text("let port = 18990").font(.code(.callout))
        HStack(spacing: 6) {
          ForEach(colors.indices, id: \.self) { index in
            RoundedRectangle(cornerRadius: 6).fill(colors[index]).frame(width: 28, height: 28)
          }
        }
        HStack(spacing: 8) {
          Button("Replace") {}.buttonStyle(.portato(wide: false))
          Button("Copy") {}.buttonStyle(.portato(.secondary, wide: false))
          Button("Not now") {}.buttonStyle(.portato(.plain, wide: false))
          Button("Remove") {}.buttonStyle(.portato(.dangerFill, wide: false))
          Button("Off") {}.buttonStyle(.portato(wide: false)).disabled(true)
          IconButton("Settings", icon: "gearshape") {}
          CopyButton(text: "")
        }
        HStack(spacing: 12) {
          StateBadge(text: "Ready", tone: .success)
          StateBadge(text: "Starting", tone: .warning)
          HStack(alignment: .firstTextBaseline, spacing: 6) {
            StatusDot(color: Theme.success)
            Text("Portato, this Mac")
          }
        }
        VStack(spacing: 0) {
          ChoiceRow(title: "Portato on this Mac", detail: "No key, no code", isPicked: true) {}
          Divider()
          ChoiceRow(title: "Claude", detail: "With your API key", isPicked: false) {}
        }
        .card()
        HStack(spacing: 16) {
          DrawnCheck(size: 24)
          Spinner()
          Picker("Voice", selection: .constant(0)) {
            Text("Mac").tag(0)
            Text("Natural").tag(1)
          }
          .pickerStyle(.segmented).fixedSize()
          Picker("Language", selection: .constant(0)) { Text("Japanese").tag(0) }.fixedSize()
        }
        Toggle("A switch that is on", isOn: .constant(true)).toggleStyle(.desk)
        Toggle("A switch that is off", isOn: .constant(false)).toggleStyle(.desk)
        TextField("Write here", text: .constant("A text field")).textFieldStyle(.roundedBorder)
      }
      .padding(24)
      .frame(width: 520, alignment: .leading)
    }
  }
#endif
