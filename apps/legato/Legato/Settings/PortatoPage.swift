import LegatoKit
import PortatoKit
import SwiftUI

/// The paired computers, and the model there.
struct PortatoPage: View {
  @Environment(AppModel.self) private var app
  @State private var isPairing = false
  @State private var forgetting: SavedHost?

  private var hosts: [SavedHost] { app.vault.hosts }

  var body: some View {
    GroupPage(title: "Portato") {
      if hosts.isEmpty {
        if app.hasPortato {
          Text(
            """
            Portato runs the model on your own Mac or Spark. Connect it with Legato, and your texts are checked there.
            """
          )
          .foregroundStyle(Theme.secondary)
          Button("Connect with Portato") { isPairing = true }.buttonStyle(.portato(scales: true))
        } else {
          steps
          Button("Pair a computer") { isPairing = true }.buttonStyle(.portato(scales: true))
        }
      } else {
        RowGroup(hosts.count == 1 ? "Your computer" : "Your computers") {
          ForEach(hosts) { host in
            if host.id != hosts.first?.id { RowLine() }
            HostRow(host: host, isPicked: app.host?.id == host.id, isAlone: hosts.count == 1) {
              app.use(host)
            } forget: {
              forgetting = host
            }
          }
          RowLine()
          ButtonRow("Connect another computer", symbol: "plus") { isPairing = true }
            .buttonStyle(.row)
        } note: {
          Text("Legato can use the models there, and nothing else.")
        }
        if app.settings.provider != .portato {
          Button("Use Portato") { app.pick(.portato) }.buttonStyle(.portato(scales: true))
        }
        // A new pairing asks the computer again, also when it is the same one.
        ModelChoiceRows(provider: .portato, connect: { isPairing = true }).id(app.host?.pairedAt)
      }
    }
    .sheet(isPresented: $isPairing) { PairSheet() }
    .alert("Forget \(forgetting?.name ?? "")?", isPresented: isForgetting, presenting: forgetting) { host in
      Button("Forget", role: .destructive) { app.forget(host) }
      Button("Cancel", role: .cancel) {}
    } message: { host in
      // The texts go to another computer then, so say it here.
      if app.host?.id == host.id, let next = app.vault.hosts.first(where: { $0.id != host.id }) {
        Text("Legato loses access until you connect again. It uses \(next.name) from now on.")
      } else {
        Text("Legato loses access until you connect again.")
      }
    }
  }

  @ViewBuilder private var steps: some View {
    Text(
      """
      Portato is a free app that runs the model on your own Mac or Spark. Pair it with Legato, and your \
      texts are checked there.
      """
    )
    .foregroundStyle(Theme.secondary)
    RowGroup {
      NumberedStep(number: 1, text: "Open Portato on the computer. Get it at [portato.si](https://portato.si).")
        .row()
      RowLine()
      NumberedStep(number: 2, text: "Go to Settings, then Remote.").row()
      RowLine()
      NumberedStep(number: 3, text: "Under Sharing mode, choose Engine only or Full control.").row()
    }
    .tint(Theme.foreground)
  }

  private var isForgetting: Binding<Bool> {
    Binding(get: { forgetting != nil }, set: { if !$0 { forgetting = nil } })
  }
}

private struct HostRow: View {
  let host: SavedHost
  let isPicked: Bool
  let isAlone: Bool
  let pick: () -> Void
  let forget: () -> Void
  @Environment(\.dynamicTypeSize) private var type

  var body: some View {
    HStack(spacing: 12) {
      Button(action: pick) {
        HStack(spacing: 12) {
          if !type.isAccessibilitySize { IconTile(systemImage: ComputerKind.icon(host.deviceKind)) }
          VStack(alignment: .leading, spacing: 2) {
            Text(host.name).font(.ui(.body, .medium))
            Text("\(ComputerKind.name(host.deviceKind)), paired \(host.pairedAt, format: .dateTime.day().month(.wide))")
              .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
          }
          .multilineTextAlignment(.leading)
          Spacer(minLength: 0)
          if isPicked, !isAlone { Image(systemName: "checkmark").foregroundStyle(Theme.foreground) }
        }
        .contentShape(.rect)
      }
      .buttonStyle(.row)
      .disabled(isAlone)
      .accessibilityAddTraits(isPicked ? .isSelected : [])
      Menu {
        Button("Forget this computer", systemImage: "trash", role: .destructive, action: forget)
      } label: {
        Image(systemName: "ellipsis").foregroundStyle(Theme.secondary).frame(width: 44, height: 44).contentShape(.rect)
      }
      .accessibilityLabel("More for \(host.name)")
    }
    .padding(.leading, 12)
    .padding(.trailing, 6)
    .padding(.vertical, 12)
  }
}
