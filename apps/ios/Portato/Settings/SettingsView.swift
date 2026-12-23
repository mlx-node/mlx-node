import PortatoKit
import SwiftUI

struct SettingsView: View {
  let session: HostSession
  @Environment(Portato.self) private var portato
  @Environment(\.dismiss) private var dismiss
  @State private var forgetting: SavedHost?

  private var hosts: [SavedHost] {
    portato.vault.hosts.contains { $0.id == session.host.id } ? portato.vault.hosts : [session.host]
  }
  private var version: String {
    Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "1.0"
  }

  var body: some View {
    NavigationStack {
      ScrollView {
        VStack(alignment: .leading, spacing: 24) {
          if session.isDemo { demo } else { device }
          section("Answers") {
            OutputLimitRow(session: session)
          } note: {
            Text(
              "The most one reply on \(session.host.name) can use in Chat and Work, with every model. Thinking can use more on top. A reply that is running keeps the old limit."
            )
          }
          section("Web search") {
            NavigationLink {
              WebSearchPage(session: session)
            } label: {
              HStack(spacing: 12) {
                Text("Search with")
                Spacer(minLength: 0)
                Text(session.state?.web?.picked.map(WebWords.name) ?? "Off").foregroundStyle(Theme.secondary)
                Image(systemName: "chevron.right").font(.ui(.footnote, .medium)).foregroundStyle(Theme.tertiary)
              }
              .settingsRow()
            }
            .buttonStyle(.row)
          } note: {
            Text("The search provider and the API keys of Chat and Work on \(session.host.name).")
          }
          if !session.isDemo { computers }
          section("About") {
            LabeledContent("Version", value: version).settingsRow()
            if let url = URL(string: "https://portato.si") {
              Divider().overlay(Theme.border)
              Link(destination: url) {
                HStack {
                  Text("Portato")
                  Spacer()
                  Text("portato.si").underline().foregroundStyle(Theme.accentStrong)
                  Image(systemName: "arrow.up.right").font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
                }
                .settingsRow()
              }
            }
          }
        }
        .padding(20)
        .readableWidth()
      }
      .scrollDismissesKeyboard(.interactively)
      .background(Theme.surface)
      .navigationTitle("Settings")
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        ToolbarItem(placement: .topBarTrailing) { Button("Close", systemImage: "xmark") { dismiss() } }
      }
      .alert("Forget \(forgetting?.name ?? "")?", isPresented: isForgetting, presenting: forgetting) { host in
        Button("Forget", role: .destructive) {
          portato.forget(host)
          if portato.session?.id != session.id { dismiss() }
        }
        Button("Cancel", role: .cancel) {}
      } message: { host in
        let hasPages = portato.pages.pages.contains { $0.hostId == host.id }
        let more = hasPages ? " The pages that you kept from it are removed." : ""
        Text("This device loses access until you pair again.\(more)")
      }
    }
    .foregroundStyle(Theme.foreground)
    .tint(Theme.foreground)
  }

  @ViewBuilder private var device: some View {
    section("This device") {
      DeviceNameRow(vault: portato.vault)
    } note: {
      Text("Your computers show this name. iOS does not tell an app the name that you gave this device.")
    }
    section("Notifications") {
      NotificationRows(push: portato.push, hosts: hosts)
    } note: {
      Text(
        "Your computer encrypts each notification for this \(UIDevice.current.model). Portato's push service and Apple cannot read it."
      )
    }
  }

  private var computers: some View {
    section("Paired computers") {
      ForEach(hosts) { host in
        if host.id != hosts.first?.id { Divider().overlay(Theme.border) }
        HostCard(host: host, link: host.id == session.host.id ? session.link : nil) { forgetting = host }
      }
    }
  }

  private var demo: some View {
    section("Demo") {
      Button {
        dismiss()
        portato.leaveDemo()
      } label: {
        Label("Leave the demo", systemImage: "rectangle.portrait.and.arrow.right")
          .frame(maxWidth: .infinity, alignment: .leading).settingsRow()
      }
      .buttonStyle(.row)
    } note: {
      Text("The computer in this demo is not real. Nothing is saved, and nothing is sent. Leave the demo to pair your own.")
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

  private var isForgetting: Binding<Bool> {
    Binding(get: { forgetting != nil }, set: { if !$0 { forgetting = nil } })
  }
}

extension View {
  func settingsRow() -> some View {
    padding(.horizontal, 16).padding(.vertical, 12).frame(minHeight: 48).contentShape(.rect)
  }
}

private struct HostCard: View {
  let host: SavedHost
  /// The link of the open host; nil for another one.
  let link: LinkState?
  let forget: () -> Void

  var body: some View {
    VStack(alignment: .leading, spacing: 10) {
      HStack(spacing: 8) {
        Image(systemName: DeviceKind.icon(host.deviceKind)).foregroundStyle(Theme.secondary)
        Text(host.name).font(.ui(.body, .medium))
      }
      if let link {
        HStack(alignment: .firstTextBaseline, spacing: 7) {
          StatusDot(color: link.color, isPulsing: link == .connecting)
          Text(path(link))
        }
        .font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
      }
      Text("\(host.addresses.first.map { "\($0):\(String(host.port)) · " } ?? "")id \(host.id.prefix(8))")
        .font(.code(.footnote)).foregroundStyle(Theme.tertiary)
      Button("Forget", role: .destructive, action: forget)
        .font(.ui(.subheadline, .medium)).foregroundStyle(Theme.danger).buttonStyle(.borderless)
        .frame(minWidth: 44, minHeight: 44, alignment: .leading)
        .contentShape(.rect)
        .accessibilityLabel("Forget \(host.name)")
    }
    .frame(maxWidth: .infinity, alignment: .leading)
    .padding(.horizontal, 16)
    .padding(.top, 14)
    .padding(.bottom, 4)
  }

  private func path(_ link: LinkState) -> String {
    switch link {
    case .online(.direct): "On this network"
    case .online(.relay): "Through Cloudflare"
    default: link.word
    }
  }
}
