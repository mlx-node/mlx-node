#nullable enable

using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Threading.Tasks;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoDesk;
using LegatoWin.AppState;
using LegatoWin.Design;
using LegatoWin.Pair;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;

namespace LegatoWin.Settings;

/// <summary>
/// Settings page for choosing where the language model runs: Portato on this PC, paired computers, or cloud APIs.
/// Ported 1:1 from LegatoMac/Settings/ModelPage.swift.
/// </summary>
public sealed class ModelPage : UserControl
{
    public ModelPage(DeskModel app, PortatoWatch portato)
    {
        var body = new SettingsPageBody(
            "This model translates, explains and rewrites your texts. You can change it at any time.");
        body.Add(new ModelChooserView(app, portato, isMain: false));
        Content = body;
    }
}

/// <summary>
/// Reusable model source chooser used by both ModelPage and Setup Step 2.
/// Ported 1:1 from LegatoMac/Settings/ModelPage.swift ModelChooser.
/// </summary>
public sealed class ModelChooserView : UserControl
{
    private const string ModelNote = "Another model than the one that runs there takes a while to load.";

    private readonly DeskModel _app;
    private readonly PortatoWatch _portato;
    private readonly bool _isMain;

    private readonly StackPanel _root;
    private readonly RowGroup _computerGroup;
    private readonly RowGroup _cloudGroup;
    private readonly Dictionary<Provider, CompanyRow> _companyRows = new();

    private Provider? _openCompany;
    private string? _lastPortatoKey;
    private ModelMenuRow? _portatoModelRow;

    public ModelChooserView(DeskModel app, PortatoWatch portato, bool isMain = false)
    {
        _app = app;
        _portato = portato;
        _isMain = isMain;

        _computerGroup = new RowGroup
        {
            Title = "On your own computer",
            Note = "Legato has Engine only access to a paired computer: the models, and nothing else.",
        };

        _cloudGroup = new RowGroup
        {
            Title = "With your own API key",
            Note = "You pay the company for what you use. A key is a long password that you get on its website.",
        };

        foreach (Provider provider in ProviderExtensions.All.Where(p => p.NeedsKey()))
        {
            Provider captured = provider;
            var row = new CompanyRow(
                _app,
                captured,
                isOpen: _openCompany == captured,
                onToggle: () => ToggleCompany(captured),
                onAskConsent: () => AskConsentAndPickAsync(captured));
            _companyRows[captured] = row;
            _cloudGroup.AddRow(row);
        }

        _root = new StackPanel { Spacing = 24 };
        _root.Children.Add(_computerGroup);
        _root.Children.Add(_cloudGroup);

        Content = _root;

        Loaded += OnLoaded;
        Unloaded += OnUnloaded;

        RebuildComputerGroup();
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged += OnChanged;
        _portato.Changed += OnChanged;
        RefreshAll();
    }

    private void OnUnloaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged -= OnChanged;
        _portato.Changed -= OnChanged;
    }

    private void OnChanged()
    {
        DispatcherQueue?.TryEnqueue(RefreshAll);
    }

    private void RefreshAll()
    {
        RebuildComputerGroup();
        foreach (CompanyRow row in _companyRows.Values)
        {
            row.Refresh();
        }
    }

    private void ToggleCompany(Provider provider)
    {
        _openCompany = _openCompany == provider ? null : provider;
        foreach (var (p, row) in _companyRows)
        {
            row.IsOpen = p == _openCompany;
        }
    }

    private async Task AskConsentAndPickAsync(Provider provider)
    {
        await ConsentDialog.ShowAsync(XamlRoot, _app, provider, () => _app.Pick(ModelSource.Company(provider)));
    }

    private void RebuildComputerGroup()
    {
        _computerGroup.ClearRows();

        // 1. Portato on this PC
        _computerGroup.AddRow(BuildThisPcRow());

        // 2. Paired computers
        IReadOnlyList<PairedHost> hosts = _app.Vault.Hosts;
        foreach (PairedHost host in hosts)
        {
            _computerGroup.AddRow(BuildPairedHostRow(host));
        }

        // 3. Pair another computer button row
        _computerGroup.AddRow(ArcUi.CreateButtonRow("Pair another computer", "plus", OpenPairDialog));

        // 4. Portato model picker when Portato is active
        if (_app.Settings.Provider == Provider.Portato)
        {
            PairedHost? picked = hosts.FirstOrDefault(h => h.Id == _app.Settings.HostId);
            string key = $"{_app.Settings.HostId}|{picked?.PairedAt.ToUnixTimeSeconds()}|{_portato.IsReady}";
            if (_portatoModelRow is null || _lastPortatoKey != key)
            {
                _lastPortatoKey = key;
                _portatoModelRow = new ModelMenuRow(_app, "Model", Provider.Portato, isCheck: false, detail: ModelNote);
            }
            _computerGroup.AddRow(_portatoModelRow);
        }
        else
        {
            _lastPortatoKey = null;
            _portatoModelRow = null;
        }
    }

    private UIElement BuildThisPcRow()
    {
        var (badgeText, badgeTone) = _portato.Badge;
        bool isPicked = _app.Source == ModelSource.ThisDevice();

        var sourceBtn = new SourceButton(
            "Portato on this PC",
            _portato.Detail,
            isPicked,
            () => _app.Pick(ModelSource.ThisDevice()));

        var badge = new StateBadge
        {
            Text = badgeText,
            Tone = badgeTone.ToArcTone(),
            IsLive = _portato.IsOpening,
            VerticalAlignment = VerticalAlignment.Center,
        };

        var trailing = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 8,
            VerticalAlignment = VerticalAlignment.Center,
        };
        trailing.Children.Add(badge);

        if (!_portato.IsOpening)
        {
            ArcButtonKind btnKind = _isMain && !_app.IsModelReady(_portato)
                ? ArcButtonKind.Primary
                : ArcButtonKind.Secondary;

            switch (_portato.Status.State)
            {
                case PortatoState.Missing:
                    trailing.Children.Add(ArcUi.CreateButton("Get Portato", btnKind, () => ArcUi.OpenUri(PortatoWatch.Website)));
                    break;
                case PortatoState.Closed:
                case PortatoState.EngineOff:
                    trailing.Children.Add(ArcUi.CreateButton("Open Portato", btnKind, () => _portato.Open()));
                    break;
            }
        }

        var grid = new Grid
        {
            ColumnSpacing = 10,
            Padding = new Thickness(0, 0, 10, 0),
        };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        Grid.SetColumn(sourceBtn, 0);
        Grid.SetColumn(trailing, 1);
        grid.Children.Add(sourceBtn);
        grid.Children.Add(trailing);
        return grid;
    }

    private UIElement BuildPairedHostRow(PairedHost host)
    {
        bool isPicked = _app.Source == ModelSource.Paired(host.Id);
        string day = host.PairedAt.ToLocalTime().ToString("d MMMM", CultureInfo.InvariantCulture);

        var sourceBtn = new SourceButton(
            host.Name,
            $"{ComputerKind.Name(host.DeviceKind)}, paired {day}",
            isPicked,
            () => _app.Pick(ModelSource.Paired(host.Id)));

        var forgetBtn = ArcUi.CreateButton("Forget", ArcButtonKind.Plain, () => _ = ConfirmForgetAsync(host, isPicked));
        forgetBtn.VerticalAlignment = VerticalAlignment.Center;
        AutomationProperties.SetName(forgetBtn, $"Forget {host.Name}");

        var grid = new Grid
        {
            ColumnSpacing = 4,
            Padding = new Thickness(0, 0, 6, 0),
        };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        Grid.SetColumn(sourceBtn, 0);
        Grid.SetColumn(forgetBtn, 1);
        grid.Children.Add(sourceBtn);
        grid.Children.Add(forgetBtn);
        return grid;
    }

    private async Task ConfirmForgetAsync(PairedHost host, bool isPicked)
    {
        string msg = isPicked
            ? "Legato loses access until you pair again. It uses Portato on this PC from now on."
            : "Legato loses access until you pair again.";

        ContentDialogResult res = await ArcUi.ShowConfirmDialogAsync(
            XamlRoot,
            $"Forget {host.Name}?",
            msg,
            primaryText: "Forget",
            closeText: "Cancel",
            isDanger: true);

        if (res == ContentDialogResult.Primary)
        {
            _app.Forget(host);
        }
    }

    private void OpenPairDialog()
    {
        PairDialog.Show(_app.Vault, host =>
        {
            DispatcherQueue?.TryEnqueue(() => _app.Paired(host));
        });
    }
}
