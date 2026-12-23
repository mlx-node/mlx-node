import PortatoKit
import SwiftUI

/// The first run: the same questions as on the computer, on one page, each with its default. It needs no model.
struct PersonalStartView: View {
  let session: HostSession
  @State private var answers = PersonalStart()
  @State private var problem: String?
  @State private var failures = 0

  /// `PERSONAL_LIMITS.name`
  private static let maxName = 40

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 24) {
        VStack(alignment: .leading, spacing: 8) {
          Text("Meet Personal").font(.display(.title2)).displayTracking(22).accessibilityAddTraits(.isHeader)
          Text("It remembers, reminds, watches and prepares. It works on \(session.host.name), also when this app is closed.")
            .foregroundStyle(Theme.secondary)
        }
        .fixedSize(horizontal: false, vertical: true)
        you
        style
        morning
        notes
      }
      .padding(20)
      .readableWidth()
    }
    .scrollDismissesKeyboard(.interactively)
    .safeAreaInset(edge: .bottom, spacing: 0) { bar }
    .sensoryFeedback(.error, trigger: failures)
  }

  private var bar: some View {
    VStack(spacing: 8) {
      if let problem { ProblemLine(text: problem) }
      AsyncButton("Start", action: start).buttonStyle(.portato()).disabled(!session.link.isOnline || gap != nil)
      if let line = !session.link.isOnline ? "\(session.host.name) is not connected." : gap {
        Text(line).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
      }
    }
    .padding(.horizontal, 20)
    .padding(.vertical, 12)
    .readableWidth()
    .background(Theme.background)
    .overlay(alignment: .top) { Theme.borderSubtle.frame(height: 1) }
  }

  private var gap: String? {
    answers.userName.utf16.count > Self.maxName ? "The name can have \(Self.maxName) characters." : nil
  }

  private func start() async {
    problem = nil
    do throws(RemoteError) {
      try await session.personal.start(answers)
    } catch {
      problem = error.message
      failures += 1
    }
  }

  // MARK: Questions

  private var you: some View {
    section("What should I call you?") {
      TextField("", text: $answers.userName, prompt: Text("Your name").foregroundStyle(Theme.tertiary))
        .textContentType(.givenName)
        .submitLabel(.done)
        .settingsRow()
        .accessibilityLabel("Your name")
      Divider().overlay(Theme.border)
      MenuRow(title: "Language", value: answers.language.map(Self.name(ofLanguage:)) ?? Self.sameLanguage) {
        Picker("Language", selection: $answers.language) {
          Text(Self.sameLanguage).tag(String?.none)
          ForEach(PersonalStart.languages, id: \.self) { Text(Self.name(ofLanguage: $0)).tag(Optional($0)) }
        }
      }
    } note: {
      Text(
        "For what I write by myself. An answer is in the language you write in. Short lines of the app are in English.")
    }
  }

  private static let sameLanguage = "Same as the computer"

  /// In its own words.
  private static func name(ofLanguage tag: String) -> String {
    PersonalWords.line(Locale(identifier: tag).localizedString(forIdentifier: tag) ?? tag)
  }

  private var style: some View {
    section("How should I write?") {
      ForEach(WritingStyle.allCases, id: \.self) { style in
        ChoiceRow(title: Self.name(style), detail: Self.detail(style), isPicked: answers.style == style) {
          answers.style = style
        }
      }
    }
  }

  private static func name(_ style: WritingStyle) -> String {
    switch style {
    case .short: "Short"
    case .warm: "Warm"
    case .thorough: "Thorough"
    }
  }

  private static func detail(_ style: WritingStyle) -> String {
    switch style {
    case .short: "The answer first, few words"
    case .warm: "Friendly, like a person you know"
    case .thorough: "With reasons and details"
    }
  }

  private var morning: some View {
    section("A brief in the morning?") {
      Toggle(isOn: $answers.hasBrief) { title("Morning brief", "At most three points: what needs you and by when.") }
        .tint(Theme.success).settingsRow()
      if answers.hasBrief {
        Divider().overlay(Theme.border)
        ClockRow(title: "Time", time: $answers.briefTime)
        Divider().overlay(Theme.border)
        MenuRow(title: "Days", value: Self.name(answers.briefDays)) {
          Picker("Days", selection: $answers.briefDays) {
            ForEach(PersonalStart.Days.allCases, id: \.self) { Text(Self.name($0)).tag($0) }
          }
        }
      }
      Divider().overlay(Theme.border)
      Toggle(isOn: $answers.isQuietAtNight) { title("Quiet hours", "Notifications wait. Reminders still come at their time.") }
        .tint(Theme.success).settingsRow()
      if answers.isQuietAtNight {
        Divider().overlay(Theme.border)
        ClockRow(title: "From", time: $answers.quietFrom)
        Divider().overlay(Theme.border)
        ClockRow(title: "To", time: $answers.quietTo)
      }
    } note: {
      Text("Times are those of \(session.host.name).")
      if answers.hasBrief {
        Text("Portato does not wake a sleeping computer. The brief comes when it wakes, up to 4 hours late.")
      }
    }
    .motion(Motion.smooth, value: answers.hasBrief)
    .motion(Motion.smooth, value: answers.isQuietAtNight)
  }

  private static func name(_ days: PersonalStart.Days) -> String {
    switch days {
    case .daily: "Every day"
    case .weekdays: "Monday to Friday"
    }
  }

  private var notes: some View {
    section("May I keep notes from what you type?") {
      Toggle(isOn: $answers.learns) {
        title("Keep notes from what I type", "You can turn this off in the settings of Personal on \(session.host.name).")
      }
      .tint(Theme.success).settingsRow()
    } note: {
      Text("They stay on \(session.host.name). You can read, change and delete each one.")
      Text("A web search sends its words to your search provider.")
    }
  }

  private func title(_ title: String, _ detail: String) -> some View {
    VStack(alignment: .leading, spacing: 2) {
      Text(title)
      Text(detail).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
    }
  }

  private func section(
    _ title: String, @ViewBuilder rows: () -> some View, @ViewBuilder note: () -> some View = { EmptyView() }
  ) -> some View {
    VStack(alignment: .leading, spacing: 8) {
      GroupLabel(title: title)
      VStack(alignment: .leading, spacing: 0, content: rows).card()
      note().font(.ui(.footnote)).foregroundStyle(Theme.secondary)
    }
  }
}

/// A name and its choice, which opens the picker as a menu. With a large type the choice stands below the name.
struct MenuRow<Choice: View>: View {
  let title: String
  let value: String
  @ViewBuilder let picker: Choice
  @Environment(\.dynamicTypeSize) private var type

  var body: some View {
    let layout =
      type.isAccessibilitySize
      ? AnyLayout(VStackLayout(alignment: .leading, spacing: 2)) : AnyLayout(HStackLayout(spacing: 12))
    Menu {
      picker.pickerStyle(.inline).labelsHidden()
    } label: {
      layout {
        Text(title).frame(maxWidth: .infinity, alignment: .leading)
        HStack(spacing: 6) {
          Text(value)
          Image(systemName: "chevron.up.chevron.down").font(.ui(.caption)).foregroundStyle(Theme.secondary)
        }
        .layoutPriority(1)
      }
      .multilineTextAlignment(.leading)
      .foregroundStyle(Theme.foreground)
      .settingsRow()
    }
    .buttonStyle(.plain)
    .accessibilityLabel(title)
    .accessibilityValue(value)
  }
}

/// A clock time `HH:MM` of the computer. The wheel has no zone, so this phone's zone and its summer time do not count.
struct ClockRow: View {
  let title: String
  @Binding var time: String

  var body: some View {
    ClockPicker(
      title: title,
      minutes: Binding(get: { PlanEdit.minutes(time) ?? 0 }, set: { time = PlanEdit.time($0) }))
  }
}

struct ClockPicker: View {
  let title: String
  /// Since 00:00.
  @Binding var minutes: Int

  private static let zone = TimeZone(secondsFromGMT: 0) ?? .current

  var body: some View {
    DatePicker(title, selection: date, displayedComponents: .hourAndMinute)
      .environment(\.timeZone, Self.zone)
      .padding(.vertical, -4)
      .settingsRow()
  }

  private var date: Binding<Date> {
    Binding(
      get: { Date(timeIntervalSince1970: Double(minutes) * 60) },
      set: { minutes = ((Int($0.timeIntervalSince1970) / 60) % 1440 + 1440) % 1440 })
  }
}
