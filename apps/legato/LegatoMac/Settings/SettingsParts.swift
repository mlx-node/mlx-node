import SwiftUI

/// One page of the settings: groups under each other, on a width that reads well.
struct SettingsPageBody<Content: View>: View {
  /// One or two sentences under the title of the page.
  var intro: String?
  @ViewBuilder let content: Content

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 24) {
        if let intro {
          Text(intro).foregroundStyle(Theme.secondary).fixedSize(horizontal: false, vertical: true)
            .padding(.horizontal, 4)
        }
        content
      }
      .padding(.horizontal, 28)
      .padding(.top, 4)
      .padding(.bottom, 32)
      .frame(maxWidth: 640, alignment: .leading)
      .frame(maxWidth: .infinity)
    }
    .scrollBounceBehavior(.basedOnSize)
    .font(.ui(.callout))
  }
}

/// A title with a line under it, and a control at the end. A control that does not fit there goes under the words.
struct SettingRow<Control: View>: View {
  let title: String
  var detail: String?
  @ViewBuilder let control: Control

  var body: some View {
    ViewThatFits(in: .horizontal) {
      HStack(spacing: 16) {
        // The ideal width of a long text is one line, and nothing would fit beside it.
        words.frame(minWidth: 200, idealWidth: 200, maxWidth: .infinity, alignment: .leading)
        control.fixedSize()
      }
      VStack(alignment: .leading, spacing: 8) {
        words
        control
      }
    }
    .row()
  }

  private var words: some View {
    VStack(alignment: .leading, spacing: 2) {
      Text(title)
      if let detail { Text(detail).font(.ui(.footnote)).foregroundStyle(Theme.secondary) }
    }
    .fixedSize(horizontal: false, vertical: true)
  }
}

/// A switch in a card of rows.
struct SwitchRow: View {
  let title: String
  var detail: String?
  @Binding var isOn: Bool

  var body: some View {
    Toggle(isOn: $isOn) {
      VStack(alignment: .leading, spacing: 2) {
        Text(title)
        if let detail { Text(detail).font(.ui(.footnote)).foregroundStyle(Theme.secondary) }
      }
      .fixedSize(horizontal: false, vertical: true)
    }
    .toggleStyle(.desk)
    .padding(.horizontal, 14)
    .padding(.vertical, 7)
  }
}

/// A menu that shows the picked choice.
struct ChoiceMenu<Value: Hashable, Choices: View>: View {
  /// For VoiceOver. The row has the words for the eye.
  let title: String
  /// The name of the picked choice.
  let value: String
  @Binding var picked: Value
  @ViewBuilder let choices: Choices

  var body: some View {
    MenuButton(title: title, value: value) {
      Picker(title, selection: $picked) { choices }.pickerStyle(.inline).labelsHidden()
    }
  }
}

/// The look of a menu: its words and the two arrows, on a quiet ground.
struct MenuButton<Items: View>: View {
  let title: String
  let value: String
  @ViewBuilder let items: Items

  var body: some View {
    Menu {
      items
    } label: {
      HStack(spacing: 6) {
        Text(value).multilineTextAlignment(.leading).foregroundStyle(Theme.foreground)
        Image(systemName: "chevron.up.chevron.down").font(.ui(.caption2, .medium)).foregroundStyle(Theme.tertiary)
      }
      .padding(.leading, 10)
      .padding(.trailing, 8)
      .frame(minHeight: Theme.reach)
      .hoverGround(radius: Theme.controlRadius)
      .background(Theme.muted, in: .rect(cornerRadius: Theme.controlRadius, style: .continuous))
      .contentShape(.rect)
    }
    .menuStyle(.button)
    .buttonStyle(.plain)
    .menuIndicator(.hidden)
    .accessibilityLabel(title)
    .accessibilityValue(value)
  }
}

/// A box for several lines of text. It grows with them.
struct TextArea: View {
  let label: String
  let prompt: String
  @Binding var text: String
  var least: CGFloat = 72

  var body: some View {
    // The text decides the height: an editor takes all that it gets.
    Text(text.isEmpty || text.last?.isNewline == true ? text + " " : text)
      .lineSpacing(3)
      .padding(.horizontal, 5)
      .frame(maxWidth: .infinity, minHeight: least, alignment: .topLeading)
      .hidden()
      .overlay {
        TextEditor(text: $text)
          .lineSpacing(3)
          .scrollContentBackground(.hidden)
          .scrollDisabled(true)
          .accessibilityLabel(label)
      }
      .overlay(alignment: .topLeading) {
        if text.isEmpty {
          Text(prompt).lineSpacing(3).foregroundStyle(Theme.tertiary).padding(.horizontal, 5)
            .allowsHitTesting(false).accessibilityHidden(true)
        }
      }
      .font(.ui(.callout))
      .padding(.horizontal, 9)
      .padding(.vertical, 11)
      .card()
  }
}

/// One line to write in, with the edge of a card.
struct FieldBox<Field: View, End: View>: View {
  var border = Theme.borderStrong
  @ViewBuilder let field: Field
  @ViewBuilder let end: End

  init(
    border: Color = Theme.borderStrong, @ViewBuilder field: () -> Field, @ViewBuilder end: () -> End = { EmptyView() }
  ) {
    self.border = border
    self.field = field()
    self.end = end()
  }

  var body: some View {
    HStack(spacing: 4) {
      field.textFieldStyle(.plain).frame(maxWidth: .infinity)
      end
    }
    .padding(.leading, 12)
    .padding(.trailing, 4)
    .frame(minHeight: 36)
    .card(radius: Theme.controlRadius, border: border)
  }
}

/// A small filled part under a row, such as the details of a company.
struct RowDetails<Content: View>: View {
  @ViewBuilder let content: Content

  var body: some View {
    VStack(alignment: .leading, spacing: 12) { content }
      .frame(maxWidth: .infinity, alignment: .leading)
      .padding(14)
  }
}

/// Goes to another page of the settings.
struct PageLink: View {
  let title: String
  let page: SettingsPage
  @Environment(DeskModel.self) private var app

  var body: some View {
    Button(title) { app.settingsPage = page }.buttonStyle(.portato(.secondary, wide: false, scales: true))
  }
}

/// Something that keeps a page from its work, with the button that helps.
struct HintCard<Actions: View>: View {
  let text: String
  @ViewBuilder let actions: Actions

  var body: some View {
    ViewThatFits(in: .horizontal) {
      HStack(spacing: 12) {
        ProblemLine(text: text, tone: .warning).frame(minWidth: 280)
        actions
      }
      VStack(alignment: .leading, spacing: 10) {
        ProblemLine(text: text, tone: .warning)
        actions
      }
    }
    .padding(12)
    .background(Tone.warning.fill, in: .rect(cornerRadius: Theme.cardRadius, style: .continuous))
  }
}
