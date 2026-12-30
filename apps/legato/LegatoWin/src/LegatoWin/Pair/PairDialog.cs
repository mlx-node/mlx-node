#nullable enable

using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using LegatoCore.Model;
using LegatoCore.Remote;
using LegatoCore.Shared;
using LegatoCore.Store;
using LegatoWin.Design;
using LegatoWin.Menu;
using LegatoWin.Settings;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Text;
using Microsoft.UI.Windowing;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Automation.Peers;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Input;
using Microsoft.UI.Xaml.Media;
using Windows.System;
using Windows.UI;

namespace LegatoWin.Pair;

/// <summary>
/// Dedicated 460x480 WinUI 3 pairing window wrapping MdnsBrowser and PairingFlow(RemoteScope.Inference)
/// across all 6 stages: Find, Wait, Ask, Codes, Paired, and Failed.
/// Ported 1:1 from LegatoMac/Pair/PairSheet.swift, FindPage.swift, and CodePage.swift.
/// </summary>
public sealed class PairDialog : Window
{
    private enum PairPageKind
    {
        Find,
        Wait,
        Ask,
        Codes,
        Paired,
        Failed,
    }

    private enum ManualWay
    {
        None,
        Address,
        Code,
    }

    private abstract record PairRequest(string Name);
    private sealed record NearbyRequest(NearbyHost Host) : PairRequest(Host.Name);
    private sealed record AddressRequest(string Address, int Port) : PairRequest(Address);
    private sealed record CodeRequest(string Code) : PairRequest("the computer");

    private readonly IHostVault _vault;
    private readonly Action<PairedHost> _onPaired;
    private readonly MdnsBrowser _browser = new();

    private readonly Grid _root;
    private readonly Border _titleDragRegion;
    private readonly ContentPresenter _stageHost;

    private PairingFlow? _flow;
    private PairRequest? _lastRequest;
    private IReadOnlyList<NearbyHost> _hosts = [];
    private PairPageKind _currentPage = PairPageKind.Find;
    private string? _discoveredName;
    private bool _sawCodes;
    private bool _notifiedPaired;
    private bool _isLateEmpty;
    private DateTimeOffset? _stickyPinUntil;
    private ManualWay _manualWay = ManualWay.None;
    private string _addressDraft = string.Empty;
    private string _portDraft = "8443";
    private string _codeDraft = string.Empty;
    private string? _manualProblem;

    // Live Codes stage state preserved across wrong-PIN retries
    private TextBox? _pinInput;
    private Border? _pinBorder;
    private TextBox? _verifyInput;
    private Border? _verifyBorder;
    private Button? _pairSubmitButton;
    private ProblemLine? _codesProblemLine;
    private TextBlock? _pinCountdownText;
    private TextBlock? _askCountdownText;
    private string _pinValue = string.Empty;
    private string _verifyValue = string.Empty;

    private Microsoft.UI.Dispatching.DispatcherQueueTimer? _clockTimer;
    private CancellationTokenSource? _lateEmptyCts;

    public PairDialog(IHostVault vault, Action<PairedHost> onPaired)
    {
        _vault = vault;
        _onPaired = onPaired;
        Title = "Pair a computer";
        Windows.DeskPanelWindow.RegisterWindow(this);

        _titleDragRegion = new Border
        {
            Height = 32,
            Background = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0)),
            HorizontalAlignment = HorizontalAlignment.Stretch,
            VerticalAlignment = VerticalAlignment.Top,
        };

        _stageHost = new ContentPresenter
        {
            HorizontalAlignment = HorizontalAlignment.Stretch,
            VerticalAlignment = VerticalAlignment.Stretch,
        };

        _root = new Grid();
        _root.RowDefinitions.Add(new RowDefinition { Height = new GridLength(32) });
        _root.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
        Grid.SetRow(_titleDragRegion, 0);
        Grid.SetRow(_stageHost, 1);
        _root.Children.Add(_titleDragRegion);
        _root.Children.Add(_stageHost);

        Content = _root;

        ArcUi.ConfigureWindow(
            this,
            _root,
            _titleDragRegion,
            widthDip: 460,
            heightDip: 480,
            minWidthDip: 460,
            minHeightDip: 480,
            resizable: false,
            maximizable: false,
            minimizable: false);

        _root.ActualThemeChanged += (_, _) => ApplyRootTheme();
        _root.KeyDown += OnRootKeyDown;
        ApplyRootTheme();

        _browser.HostsChanged += OnBrowserHostsChanged;
        _browser.Start();
        StartLateEmptyTimer();

        Closed += OnWindowClosed;

        RenderCurrentStage(animate: false);
    }

    public static PairDialog Show(IHostVault vault, Action<PairedHost> onPaired)
    {
        var dialog = new PairDialog(vault, onPaired);
        dialog.Activate();
        return dialog;
    }

    private void ApplyRootTheme()
    {
        _root.Background = ArcTheme.BackgroundBrush(_root.ActualTheme);
    }

    private void OnWindowClosed(object sender, WindowEventArgs args)
    {
        StopClockTimer();
        CancelLateEmptyTimer();
        _browser.HostsChanged -= OnBrowserHostsChanged;
        _browser.Dispose();
        if (_flow is not null)
        {
            _flow.StageChanged -= OnFlowStageChanged;
            _flow.Dispose();
            _flow = null;
        }
    }

    private void OnRootKeyDown(object sender, KeyRoutedEventArgs e)
    {
        if (e.Key != VirtualKey.Escape) return;
        e.Handled = true;
        if (_currentPage is PairPageKind.Find or PairPageKind.Paired)
        {
            Close();
        }
        else
        {
            CancelPairing();
        }
    }

    private void OnBrowserHostsChanged(IReadOnlyList<NearbyHost> hosts)
    {
        DispatcherQueue?.TryEnqueue(() =>
        {
            _hosts = hosts;
            if (_currentPage == PairPageKind.Find)
            {
                RenderFindStage(animate: false);
            }
        });
    }

    private void OnFlowStageChanged(PairingStage stage)
    {
        DispatcherQueue?.TryEnqueue(() => HandleStageUpdate(stage));
    }

    private void StartLateEmptyTimer()
    {
        CancelLateEmptyTimer();
        _isLateEmpty = false;
        var cts = new CancellationTokenSource();
        _lateEmptyCts = cts;
        _ = Task.Run(async () =>
        {
            try
            {
                await Task.Delay(TimeSpan.FromSeconds(4), cts.Token);
                if (!cts.IsCancellationRequested)
                {
                    DispatcherQueue?.TryEnqueue(() =>
                    {
                        _isLateEmpty = true;
                        if (_currentPage == PairPageKind.Find && _hosts.Count == 0)
                        {
                            RenderFindStage(animate: false);
                        }
                    });
                }
            }
            catch (OperationCanceledException)
            {
            }
        });
    }

    private void CancelLateEmptyTimer()
    {
        if (_lateEmptyCts is not null)
        {
            _lateEmptyCts.Cancel();
            _lateEmptyCts.Dispose();
            _lateEmptyCts = null;
        }
    }

    private void SendRequest(PairRequest request)
    {
        if (_flow is not null)
        {
            _flow.StageChanged -= OnFlowStageChanged;
            _flow.Dispose();
            _flow = null;
        }

        _lastRequest = request;
        _discoveredName = null;
        _sawCodes = false;
        _notifiedPaired = false;
        _stickyPinUntil = null;
        _pinValue = string.Empty;
        _verifyValue = string.Empty;

        var flow = new PairingFlow(_vault, RemoteScope.Inference, deviceKind: "windows");
        flow.StageChanged += OnFlowStageChanged;
        _flow = flow;

        switch (request)
        {
            case NearbyRequest nr:
                _ = flow.RequestAsync(nr.Host);
                break;
            case AddressRequest ar:
                _ = flow.RequestAsync(ar.Address, ar.Port);
                break;
            case CodeRequest cr:
                _ = flow.PairWithCodeAsync(cr.Code);
                break;
        }
    }

    private void CancelPairing()
    {
        StopClockTimer();
        if (_flow is not null)
        {
            _flow.StageChanged -= OnFlowStageChanged;
            _flow.Cancel();
            _flow.Dispose();
            _flow = null;
        }
        _sawCodes = false;
        _stickyPinUntil = null;
        _pinValue = string.Empty;
        _verifyValue = string.Empty;
        _currentPage = PairPageKind.Find;
        RenderCurrentStage(animate: true);
    }

    private void TryAgain()
    {
        if (_lastRequest is not null)
        {
            SendRequest(_lastRequest);
        }
        else
        {
            CancelPairing();
        }
    }

    private string ActiveName
    {
        get
        {
            PairingStage? stage = _flow?.Stage;
            if (!string.IsNullOrWhiteSpace(stage?.HostName)) return stage.HostName!;
            if (!string.IsNullOrWhiteSpace(_discoveredName)) return _discoveredName!;
            return _lastRequest?.Name ?? "the computer";
        }
    }

    private PairPageKind ComputePage(PairingStage? stage)
    {
        if (stage is null) return PairPageKind.Find;
        return stage.Kind switch
        {
            PairingStageKind.Find => PairPageKind.Find,
            PairingStageKind.Wait => PairPageKind.Wait,
            PairingStageKind.Ask => PairPageKind.Ask,
            PairingStageKind.Codes => PairPageKind.Codes,
            PairingStageKind.Checking => _sawCodes ? PairPageKind.Codes : PairPageKind.Wait,
            PairingStageKind.Paired => PairPageKind.Paired,
            PairingStageKind.Failed => PairPageKind.Failed,
            _ => PairPageKind.Find,
        };
    }

    private void HandleStageUpdate(PairingStage stage)
    {
        if (!string.IsNullOrWhiteSpace(stage.HostName))
        {
            _discoveredName = stage.HostName;
        }
        if (stage.Kind == PairingStageKind.Codes)
        {
            _sawCodes = true;
            if (stage.Until is { } u) _stickyPinUntil = u;
        }

        if (stage.Kind == PairingStageKind.Paired && stage.PairedHost is { } host && !_notifiedPaired)
        {
            _notifiedPaired = true;
            _onPaired(host);
        }

        PairPageKind nextPage = ComputePage(stage);
        bool pageChanged = nextPage != _currentPage;
        _currentPage = nextPage;

        if (!pageChanged && nextPage == PairPageKind.Codes)
        {
            UpdateCodesInPlace(stage);
            return;
        }

        RenderCurrentStage(animate: pageChanged);
    }

    private void RenderCurrentStage(bool animate)
    {
        StopClockTimer();

        switch (_currentPage)
        {
            case PairPageKind.Find:
                RenderFindStage(animate);
                break;
            case PairPageKind.Wait:
                RenderWaitStage(animate);
                break;
            case PairPageKind.Ask:
                RenderAskStage(animate);
                break;
            case PairPageKind.Codes:
                RenderCodesStage(animate);
                break;
            case PairPageKind.Paired:
                RenderPairedStage(animate);
                break;
            case PairPageKind.Failed:
                RenderFailedStage(animate);
                break;
        }
    }

    private void SetStageView(UIElement view, bool animate)
    {
        _stageHost.Content = view;
        if (animate)
        {
            ArcMotion.AnimateEntrance(view, offsetY: 0, offsetX: 24, duration: ArcMotion.Smooth);
        }
    }

    // -------------------------------------------------------------------------
    // Stage 1: Find
    // -------------------------------------------------------------------------

    private void RenderFindStage(bool animate)
    {
        ElementTheme theme = _root.ActualTheme;

        var title = new TextBlock
        {
            Text = "Pair a computer",
            FontFamily = ArcFonts.DisplayMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Title2),
            CharacterSpacing = -20,
            Foreground = ArcTheme.ForegroundBrush(theme),
        };
        AutomationProperties.SetHeadingLevel(title, AutomationHeadingLevel.Level1);

        var subtitle = new TextBlock
        {
            Text = "Portato runs models on another computer. Pair it once, and Legato uses them, also from elsewhere.",
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            Foreground = ArcTheme.SecondaryBrush(theme),
            TextWrapping = TextWrapping.Wrap,
        };

        var intro = new StackPanel { Spacing = 6 };
        intro.Children.Add(title);
        intro.Children.Add(subtitle);

        // Nearby section
        var networkHeader = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 8,
            Margin = new Thickness(4, 0, 4, 0),
        };
        networkHeader.Children.Add(ArcUi.CreateGroupLabel("On this network"));
        networkHeader.Children.Add(ArcUi.CreateSpinner(14));

        UIElement networkCard;
        if (_hosts.Count == 0)
        {
            var emptyStack = new StackPanel { Spacing = 10, Padding = new Thickness(14) };
            emptyStack.Children.Add(new TextBlock
            {
                Text = _isLateEmpty ? "No computer found yet" : "Looking for computers",
                FontFamily = ArcFonts.UiMedium,
                FontWeight = FontWeights.Medium,
                FontSize = ArcFonts.Size(ArcTextStyle.Callout),
                Foreground = ArcTheme.ForegroundBrush(theme),
            });
            if (_isLateEmpty)
            {
                emptyStack.Children.Add(ArcUi.CreateNumberedStep(1, "On the other computer, open Portato and turn on Remote sharing."));
                emptyStack.Children.Add(ArcUi.CreateNumberedStep(2, "Go to Settings, then Remote."));
                emptyStack.Children.Add(ArcUi.CreateNumberedStep(3, "Under Sharing mode, choose Engine only or Full control."));
            }
            networkCard = ArcUi.CreateCard(emptyStack);
        }
        else
        {
            var listGroup = new RowGroup();
            foreach (NearbyHost host in _hosts)
            {
                listGroup.AddRow(BuildNearbyRow(host, theme));
            }
            networkCard = listGroup;
        }

        var nearbySection = new StackPanel { Spacing = 8 };
        nearbySection.Children.Add(networkHeader);
        nearbySection.Children.Add(networkCard);

        // Manual ways card (Address / Pairing code)
        var manualCard = BuildManualWaysCard(theme);

        var scrollContent = new StackPanel
        {
            Spacing = 20,
            Padding = new Thickness(24, 0, 24, 12),
        };
        scrollContent.Children.Add(intro);
        scrollContent.Children.Add(nearbySection);
        scrollContent.Children.Add(manualCard);

        var scroll = new ScrollViewer
        {
            VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
            HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled,
            Content = scrollContent,
        };

        var cancelBtn = ArcUi.CreateButton("Cancel", ArcButtonKind.Secondary, Close);
        cancelBtn.HorizontalAlignment = HorizontalAlignment.Right;

        var footer = new Border
        {
            Padding = new Thickness(24, 12, 24, 24),
            Child = cancelBtn,
        };

        var layout = new Grid();
        layout.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
        layout.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        Grid.SetRow(scroll, 0);
        Grid.SetRow(footer, 1);
        layout.Children.Add(scroll);
        layout.Children.Add(footer);

        SetStageView(layout, animate);
    }

    private UIElement BuildNearbyRow(NearbyHost host, ElementTheme theme)
    {
        var tile = new IconTile(ComputerKind.Icon(host.DeviceKind));

        string subtitle = host.CanPair
            ? (host.Addresses is { Count: > 0 }
                ? $"{ComputerKind.Name(host.DeviceKind)} · {host.Addresses[0]}"
                : ComputerKind.Name(host.DeviceKind))
            : "Sharing is off there";

        var words = new StackPanel
        {
            Spacing = 2,
            VerticalAlignment = VerticalAlignment.Center,
        };
        words.Children.Add(new TextBlock
        {
            Text = host.Name,
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            Foreground = ArcTheme.ForegroundBrush(theme),
            TextTrimming = TextTrimming.CharacterEllipsis,
        });
        words.Children.Add(new TextBlock
        {
            Text = subtitle,
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
            Foreground = ArcTheme.SecondaryBrush(theme),
            TextTrimming = TextTrimming.CharacterEllipsis,
        });

        var grid = new Grid
        {
            ColumnSpacing = 12,
            Padding = new Thickness(10),
        };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        Grid.SetColumn(tile, 0);
        Grid.SetColumn(words, 1);
        grid.Children.Add(tile);
        grid.Children.Add(words);

        if (host.CanPair)
        {
            var pairBtn = ArcUi.CreateButton("Pair", ArcButtonKind.Primary, () => SendRequest(new NearbyRequest(host)));
            pairBtn.VerticalAlignment = VerticalAlignment.Center;
            AutomationProperties.SetName(pairBtn, $"Pair with {host.Name}");
            Grid.SetColumn(pairBtn, 2);
            grid.Children.Add(pairBtn);
        }

        return grid;
    }

    private UIElement BuildManualWaysCard(ElementTheme theme)
    {
        var group = new RowGroup();

        // 1. Enter an address
        group.AddRow(BuildExpandHeader(ManualWay.Address, "Enter an address", "network", theme), insertDivider: false);
        if (_manualWay == ManualWay.Address)
        {
            var addrInput = FieldBox.CreatePlainTextBox("192.168.1.42", "Address");
            addrInput.Text = _addressDraft;
            addrInput.TextChanged += (_, _) => { _addressDraft = addrInput.Text; _manualProblem = null; };

            var portInput = FieldBox.CreatePlainTextBox("8443", "Port");
            portInput.Text = _portDraft;
            portInput.TextChanged += (_, _) => { _portDraft = portInput.Text; _manualProblem = null; };

            void Connect()
            {
                string host = _addressDraft.Trim();
                if (string.IsNullOrEmpty(host))
                {
                    _manualProblem = "Type the address of the computer.";
                    RenderFindStage(animate: false);
                    return;
                }
                if (!int.TryParse(_portDraft.Trim(), out int port) || port < 1 || port > 65535)
                {
                    _manualProblem = "The port is a number from 1 to 65535.";
                    RenderFindStage(animate: false);
                    return;
                }
                _manualProblem = null;
                SendRequest(new AddressRequest(host, port));
            }

            addrInput.KeyDown += (_, e) => { if (e.Key == VirtualKey.Enter) { e.Handled = true; Connect(); } };
            portInput.KeyDown += (_, e) => { if (e.Key == VirtualKey.Enter) { e.Handled = true; Connect(); } };

            var addrBox = new FieldBox(addrInput);
            var portBox = new FieldBox(portInput) { Width = 84 };
            var connectBtn = ArcUi.CreateButton("Connect", ArcButtonKind.Primary, Connect);

            var row = new Grid { ColumnSpacing = 8 };
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            Grid.SetColumn(addrBox, 0);
            Grid.SetColumn(portBox, 1);
            Grid.SetColumn(connectBtn, 2);
            row.Children.Add(addrBox);
            row.Children.Add(portBox);
            row.Children.Add(connectBtn);

            var body = new StackPanel
            {
                Spacing = 10,
                Padding = new Thickness(14, 0, 14, 14),
            };
            body.Children.Add(row);
            if (!string.IsNullOrEmpty(_manualProblem))
            {
                body.Children.Add(new ProblemLine { Text = _manualProblem, Tone = ArcTone.Danger });
            }
            group.AddRow(body, insertDivider: false);
        }

        // 2. Paste a pairing code
        group.AddRow(BuildExpandHeader(ManualWay.Code, "Paste a pairing code", "doc.on.clipboard", theme), insertDivider: true);
        if (_manualWay == ManualWay.Code)
        {
            var hint = new TextBlock
            {
                Text = "In Portato on the computer, choose Copy pairing code and send it to this PC.",
                FontFamily = ArcFonts.UiRegular,
                FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
                Foreground = ArcTheme.SecondaryBrush(theme),
                TextWrapping = TextWrapping.Wrap,
            };

            var codeInput = FieldBox.CreatePlainTextBox("portato-pair-v1:", "Pairing code", isCode: true);
            codeInput.Text = _codeDraft;
            codeInput.TextChanged += (_, _) => { _codeDraft = codeInput.Text; _manualProblem = null; };

            void UseCode()
            {
                string raw = _codeDraft.Trim();
                if (string.IsNullOrEmpty(raw))
                {
                    _manualProblem = "Paste the pairing code from the computer.";
                    RenderFindStage(animate: false);
                    return;
                }
                _manualProblem = null;
                SendRequest(new CodeRequest(raw));
            }

            codeInput.KeyDown += (_, e) => { if (e.Key == VirtualKey.Enter) { e.Handled = true; UseCode(); } };

            var codeBox = new FieldBox(codeInput);
            var pairBtn = ArcUi.CreateButton("Pair", ArcButtonKind.Primary, UseCode);

            var row = new Grid { ColumnSpacing = 8 };
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            Grid.SetColumn(codeBox, 0);
            Grid.SetColumn(pairBtn, 1);
            row.Children.Add(codeBox);
            row.Children.Add(pairBtn);

            var body = new StackPanel
            {
                Spacing = 10,
                Padding = new Thickness(14, 0, 14, 14),
            };
            body.Children.Add(hint);
            body.Children.Add(row);
            if (!string.IsNullOrEmpty(_manualProblem))
            {
                body.Children.Add(new ProblemLine { Text = _manualProblem, Tone = ArcTone.Danger });
            }
            group.AddRow(body, insertDivider: false);
        }

        return group;
    }

    private UIElement BuildExpandHeader(ManualWay way, string title, string iconSymbol, ElementTheme theme)
    {
        bool isOpen = _manualWay == way;
        var icon = new LegatoIcon(iconSymbol, 16)
        {
            Foreground = ArcTheme.SecondaryBrush(theme),
            VerticalAlignment = VerticalAlignment.Center,
        };
        var label = new TextBlock
        {
            Text = title,
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            Foreground = ArcTheme.ForegroundBrush(theme),
            VerticalAlignment = VerticalAlignment.Center,
        };
        var chevron = new MenuChevron { IsOpen = isOpen };

        var grid = new Grid
        {
            MinHeight = 42,
            Padding = new Thickness(14, 9, 14, 9),
            ColumnSpacing = 10,
        };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        Grid.SetColumn(icon, 0);
        Grid.SetColumn(label, 1);
        Grid.SetColumn(chevron, 2);
        grid.Children.Add(icon);
        grid.Children.Add(label);
        grid.Children.Add(chevron);

        var button = ArcUi.CreateButton(grid, ArcButtonKind.Quiet, () =>
        {
            _manualWay = _manualWay == way ? ManualWay.None : way;
            _manualProblem = null;
            RenderFindStage(animate: false);
        });
        button.HorizontalAlignment = HorizontalAlignment.Stretch;
        button.HorizontalContentAlignment = HorizontalAlignment.Stretch;
        return button;
    }

    // -------------------------------------------------------------------------
    // Stage 2: Wait
    // -------------------------------------------------------------------------

    private void RenderWaitStage(bool animate)
    {
        bool isChecking = _flow?.Stage.Kind == PairingStageKind.Checking;
        string title = isChecking ? $"Checking with {ActiveName}…" : $"Connecting to {ActiveName}…";

        var spinner = ArcUi.CreateSpinner(32);
        var cancel = ArcUi.CreateButton("Cancel", ArcButtonKind.Secondary, CancelPairing);

        SetStageView(BuildCenteredStep(spinner, title, detail: null, actions: [cancel]), animate);
    }

    // -------------------------------------------------------------------------
    // Stage 3: Ask
    // -------------------------------------------------------------------------

    private void RenderAskStage(bool animate)
    {
        ElementTheme theme = _root.ActualTheme;
        DateTimeOffset until = _flow?.Stage.Until ?? DateTimeOffset.UtcNow.AddSeconds(60);

        _askCountdownText = new TextBlock
        {
            FontFamily = ArcFonts.DisplayMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Title),
            Foreground = ArcTheme.ForegroundBrush(theme),
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
        };
        UpdateAskCountdown(until);
        StartClockTimer(() => UpdateAskCountdown(until));

        string name = ActiveName;
        string detail = $"Portato on {name} asks if this PC gets Engine only access. Choose Approve there. " +
                        $"Legato can then use the models of {name}. It cannot read a conversation or a file.";
        var cancel = ArcUi.CreateButton("Cancel", ArcButtonKind.Secondary, CancelPairing);

        SetStageView(
            BuildCenteredStep(_askCountdownText, $"Waiting for {name} to allow pairing", detail, actions: [cancel]),
            animate);
    }

    private void UpdateAskCountdown(DateTimeOffset until)
    {
        if (_askCountdownText is null) return;
        int left = Math.Max(0, (int)Math.Round((until - DateTimeOffset.UtcNow).TotalSeconds));
        _askCountdownText.Text = ArcUi.FormatClock(left);
    }

    // -------------------------------------------------------------------------
    // Stage 4: Codes
    // -------------------------------------------------------------------------

    private void RenderCodesStage(bool animate)
    {
        ElementTheme theme = _root.ActualTheme;
        PairingStage? stage = _flow?.Stage;
        string name = ActiveName;
        string? foundCode = _flow?.FoundCode;
        bool isChecking = stage?.Kind == PairingStageKind.Checking;
        PairingProblem? problem = stage?.Problem;

        var title = new TextBlock
        {
            Text = foundCode is null ? $"Enter the codes from {name}" : $"Enter the PIN from {name}",
            FontFamily = ArcFonts.DisplayMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Title2),
            CharacterSpacing = -20,
            Foreground = ArcTheme.ForegroundBrush(theme),
            TextWrapping = TextWrapping.Wrap,
        };
        AutomationProperties.SetHeadingLevel(title, AutomationHeadingLevel.Level1);

        // PIN field
        var pinLabel = new TextBlock
        {
            Text = "PIN",
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            Foreground = ArcTheme.ForegroundBrush(theme),
        };

        _pinInput = CreateCodeTextBox("000 000", "PIN", _pinValue);
        _pinBorder = CreateCodeBoxBorder(_pinInput, problem?.Kind == PairingProblemKind.WrongPin, theme);
        _pinInput.TextChanged += (_, _) =>
        {
            string digits = CleanPin(_pinInput.Text);
            if (_pinInput.Text.Length > 7 && _pinInput.Text != digits)
            {
                _pinInput.Text = digits;
                _pinInput.SelectionStart = digits.Length;
            }
            _pinValue = _pinInput.Text;
            SyncCodesSubmitEnabled();
        };
        _pinInput.KeyDown += (_, e) =>
        {
            if (e.Key != VirtualKey.Enter) return;
            e.Handled = true;
            if (CanSubmitCodes()) SubmitCodes();
            else if (_verifyInput is not null) _verifyInput.Focus(FocusState.Keyboard);
        };

        var pinSection = new StackPanel { Spacing = 6 };
        pinSection.Children.Add(pinLabel);
        pinSection.Children.Add(_pinBorder);

        // Verification code section
        var verifyLabel = new TextBlock
        {
            Text = "Verification code",
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            Foreground = ArcTheme.ForegroundBrush(theme),
        };

        var verifySection = new StackPanel { Spacing = 6 };
        verifySection.Children.Add(verifyLabel);

        if (foundCode is not null)
        {
            _verifyInput = null;
            _verifyBorder = null;

            var codeDisplay = new TextBlock
            {
                Text = foundCode,
                FontFamily = ArcFonts.CodeMedium,
                FontWeight = FontWeights.Medium,
                FontSize = ArcFonts.Size(ArcTextStyle.Title2),
                CharacterSpacing = 120,
                Foreground = ArcTheme.ForegroundBrush(theme),
                IsTextSelectionEnabled = true,
            };
            verifySection.Children.Add(codeDisplay);
            verifySection.Children.Add(new TextBlock
            {
                Text = $"Check that {name} shows the same code. If it does not, click Cancel.",
                FontFamily = ArcFonts.UiRegular,
                FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
                Foreground = ArcTheme.SecondaryBrush(theme),
                TextWrapping = TextWrapping.Wrap,
            });
        }
        else
        {
            _verifyInput = CreateCodeTextBox("0000-0000", "Verification code", _verifyValue);
            _verifyBorder = CreateCodeBoxBorder(_verifyInput, problem?.Kind == PairingProblemKind.WrongVerificationCode, theme);
            _verifyInput.TextChanged += (_, _) =>
            {
                _verifyValue = _verifyInput.Text;
                SyncCodesSubmitEnabled();
            };
            _verifyInput.KeyDown += (_, e) =>
            {
                if (e.Key != VirtualKey.Enter) return;
                e.Handled = true;
                if (CanSubmitCodes()) SubmitCodes();
            };

            verifySection.Children.Add(_verifyBorder);
            verifySection.Children.Add(new TextBlock
            {
                Text = "The verification code proves that this is your computer.",
                FontFamily = ArcFonts.UiRegular,
                FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
                Foreground = ArcTheme.SecondaryBrush(theme),
                TextWrapping = TextWrapping.Wrap,
            });
        }

        _codesProblemLine = new ProblemLine
        {
            Text = problem?.Title(name) ?? string.Empty,
            Tone = ArcTone.Danger,
            Visibility = problem is not null ? Visibility.Visible : Visibility.Collapsed,
        };

        _pinCountdownText = new TextBlock
        {
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
            Visibility = _stickyPinUntil is not null ? Visibility.Visible : Visibility.Collapsed,
        };
        if (_stickyPinUntil is { } pinEnd)
        {
            UpdatePinCountdown(pinEnd);
            StartClockTimer(() => UpdatePinCountdown(pinEnd));
        }

        var body = new StackPanel { Spacing = 18 };
        body.Children.Add(title);
        body.Children.Add(pinSection);
        body.Children.Add(verifySection);
        body.Children.Add(_codesProblemLine);
        body.Children.Add(_pinCountdownText);

        var cancelBtn = ArcUi.CreateButton("Cancel", ArcButtonKind.Secondary, CancelPairing);
        _pairSubmitButton = ArcUi.CreateButton(isChecking ? "Checking" : "Pair", ArcButtonKind.Primary, SubmitCodes);

        var footer = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 8,
            HorizontalAlignment = HorizontalAlignment.Right,
        };
        footer.Children.Add(cancelBtn);
        footer.Children.Add(_pairSubmitButton);

        var layout = new Grid { Padding = new Thickness(24, 0, 24, 24) };
        layout.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
        layout.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        Grid.SetRow(body, 0);
        Grid.SetRow(footer, 1);
        layout.Children.Add(body);
        layout.Children.Add(footer);

        SyncCodesSubmitEnabled();
        SetStageView(layout, animate);

        DispatcherQueue?.TryEnqueue(() => _pinInput?.Focus(FocusState.Programmatic));
    }

    private void UpdateCodesInPlace(PairingStage stage)
    {
        ElementTheme theme = _root.ActualTheme;
        bool isChecking = stage.Kind == PairingStageKind.Checking;
        PairingProblem? problem = stage.Problem;

        if (_pairSubmitButton is not null)
        {
            _pairSubmitButton.Content = isChecking ? "Checking" : "Pair";
        }

        if (_codesProblemLine is not null)
        {
            _codesProblemLine.Text = problem?.Title(ActiveName) ?? string.Empty;
            _codesProblemLine.Visibility = problem is not null ? Visibility.Visible : Visibility.Collapsed;
        }

        if (_pinBorder is not null)
        {
            _pinBorder.BorderBrush = problem?.Kind == PairingProblemKind.WrongPin
                ? ArcTheme.DangerBrush(theme)
                : ArcTheme.BorderStrongBrush(theme);
        }
        if (_verifyBorder is not null)
        {
            _verifyBorder.BorderBrush = problem?.Kind == PairingProblemKind.WrongVerificationCode
                ? ArcTheme.DangerBrush(theme)
                : ArcTheme.BorderStrongBrush(theme);
        }

        if (!isChecking && problem is not null)
        {
            if (problem.Kind == PairingProblemKind.WrongPin && _pinInput is not null)
            {
                _pinValue = string.Empty;
                _pinInput.Text = string.Empty;
                _pinInput.Focus(FocusState.Programmatic);
                if (_pinBorder is not null) ArcMotion.AnimateShake(_pinBorder);
            }
            else if (problem.Kind == PairingProblemKind.WrongVerificationCode)
            {
                if (_verifyInput is not null)
                {
                    _verifyValue = string.Empty;
                    _verifyInput.Text = string.Empty;
                    _verifyInput.Focus(FocusState.Programmatic);
                }
                if (_verifyBorder is not null) ArcMotion.AnimateShake(_verifyBorder);
            }
        }

        SyncCodesSubmitEnabled();
    }

    private void UpdatePinCountdown(DateTimeOffset until)
    {
        if (_pinCountdownText is null) return;
        int left = Math.Max(0, (int)Math.Round((until - DateTimeOffset.UtcNow).TotalSeconds));
        _pinCountdownText.Text = left > 0
            ? $"The PIN expires in {ArcUi.FormatClock(left)}"
            : "The PIN expired.";
        _pinCountdownText.Foreground = left <= 20
            ? ArcTheme.WarningBrush(_root.ActualTheme)
            : ArcTheme.SecondaryBrush(_root.ActualTheme);
    }

    private bool CanSubmitCodes()
    {
        if (_flow?.Stage.Kind == PairingStageKind.Checking) return false;
        string pin = CleanPin(_pinValue);
        string code = CleanCode(_flow?.FoundCode ?? _verifyValue);
        return pin.Length == 6 && code.Length == 8;
    }

    private void SyncCodesSubmitEnabled()
    {
        if (_pairSubmitButton is not null)
        {
            _pairSubmitButton.IsEnabled = CanSubmitCodes();
        }
    }

    private void SubmitCodes()
    {
        if (_flow is null || !CanSubmitCodes()) return;
        string pin = CleanPin(_pinValue);
        string code = CleanCode(_flow.FoundCode ?? _verifyValue);
        string formattedCode = $"{code[..4]}-{code[4..]}";
        _ = _flow.SubmitAsync(formattedCode, pin);
    }

    private static string CleanPin(string raw) =>
        new(raw.Where(c => c is >= '0' and <= '9').Take(6).ToArray());

    private static string CleanCode(string raw) =>
        new(raw.ToUpperInvariant().Where(c => (c is >= '0' and <= '9') || (c is >= 'A' and <= 'F')).Take(8).ToArray());

    private static TextBox CreateCodeTextBox(string placeholder, string accessibleName, string initialValue)
    {
        var tb = new TextBox
        {
            Text = initialValue,
            PlaceholderText = placeholder,
            FontFamily = ArcFonts.CodeMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Title2),
            CharacterSpacing = 120,
            BorderThickness = new Thickness(0),
            Background = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0)),
            Padding = new Thickness(12, 6, 12, 6),
            VerticalAlignment = VerticalAlignment.Center,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            UseSystemFocusVisuals = false,
        };
        FieldBox.StripInputChrome(tb);
        AutomationProperties.SetName(tb, accessibleName);
        return tb;
    }

    private static Border CreateCodeBoxBorder(TextBox input, bool isWrong, ElementTheme theme) => new()
    {
        Height = 44,
        CornerRadius = new CornerRadius(ArcTheme.ControlRadius),
        BorderThickness = new Thickness(1),
        Background = ArcTheme.SurfaceBrush(theme),
        BorderBrush = isWrong ? ArcTheme.DangerBrush(theme) : ArcTheme.BorderStrongBrush(theme),
        Child = input,
    };

    // -------------------------------------------------------------------------
    // Stage 5: Paired
    // -------------------------------------------------------------------------

    private void RenderPairedStage(bool animate)
    {
        string name = _flow?.Stage.PairedHost?.Name ?? ActiveName;
        var check = new DrawnCheck { Size = 72 };
        var done = ArcUi.CreateButton("Done", ArcButtonKind.Primary, Close);

        SetStageView(
            BuildCenteredStep(check, $"Paired with {name}", "Its model works on your texts now.", actions: [done]),
            animate);
    }

    // -------------------------------------------------------------------------
    // Stage 6: Failed
    // -------------------------------------------------------------------------

    private void RenderFailedStage(bool animate)
    {
        ElementTheme theme = _root.ActualTheme;
        PairingProblem problem = _flow?.Stage.Problem ?? PairingProblem.Unreachable();
        string name = ActiveName;

        var icon = new LegatoIcon("exclamationmark.triangle", 36)
        {
            Foreground = ArcTheme.DangerBrush(theme),
        };

        var problemLine = new ProblemLine
        {
            Text = problem.Title(name),
            Tone = ArcTone.Danger,
            HorizontalAlignment = HorizontalAlignment.Center,
        };

        var advice = new TextBlock
        {
            Text = problem.Advice(name),
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            Foreground = ArcTheme.SecondaryBrush(theme),
            TextWrapping = TextWrapping.Wrap,
            TextAlignment = TextAlignment.Center,
            HorizontalAlignment = HorizontalAlignment.Center,
        };

        var center = new StackPanel
        {
            Spacing = 12,
            MaxWidth = 360,
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
        };
        center.Children.Add(icon);
        center.Children.Add(problemLine);
        center.Children.Add(advice);

        var actions = new List<UIElement>();
        if (problem.NeedsNewCode)
        {
            actions.Add(ArcUi.CreateButton("Close", ArcButtonKind.Secondary, Close));
            actions.Add(ArcUi.CreateButton("Back", ArcButtonKind.Primary, CancelPairing));
        }
        else
        {
            actions.Add(ArcUi.CreateButton("Close", ArcButtonKind.Secondary, Close));
            actions.Add(ArcUi.CreateButton("Try again", ArcButtonKind.Primary, TryAgain));
        }

        var footer = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 8,
            HorizontalAlignment = HorizontalAlignment.Right,
        };
        foreach (UIElement action in actions) footer.Children.Add(action);

        var layout = new Grid { Padding = new Thickness(24, 0, 24, 24) };
        layout.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
        layout.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        Grid.SetRow(center, 0);
        Grid.SetRow(footer, 1);
        layout.Children.Add(center);
        layout.Children.Add(footer);

        SetStageView(layout, animate);
    }

    // -------------------------------------------------------------------------
    // Shared Layout & Timer Helpers
    // -------------------------------------------------------------------------

    private UIElement BuildCenteredStep(UIElement picture, string title, string? detail, IReadOnlyList<UIElement> actions)
    {
        ElementTheme theme = _root.ActualTheme;

        var pictureHost = new Grid
        {
            MinHeight = 72,
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
            Children = { picture },
        };

        var titleText = new TextBlock
        {
            Text = title,
            FontFamily = ArcFonts.DisplayMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Title3),
            Foreground = ArcTheme.ForegroundBrush(theme),
            TextWrapping = TextWrapping.Wrap,
            TextAlignment = TextAlignment.Center,
            HorizontalAlignment = HorizontalAlignment.Center,
        };
        AutomationProperties.SetHeadingLevel(titleText, AutomationHeadingLevel.Level1);

        var center = new StackPanel
        {
            Spacing = 12,
            MaxWidth = 360,
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
        };
        center.Children.Add(pictureHost);
        center.Children.Add(titleText);

        if (!string.IsNullOrWhiteSpace(detail))
        {
            center.Children.Add(new TextBlock
            {
                Text = detail,
                FontFamily = ArcFonts.UiRegular,
                FontSize = ArcFonts.Size(ArcTextStyle.Callout),
                Foreground = ArcTheme.SecondaryBrush(theme),
                TextWrapping = TextWrapping.Wrap,
                TextAlignment = TextAlignment.Center,
                HorizontalAlignment = HorizontalAlignment.Center,
            });
        }

        var footer = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 8,
            HorizontalAlignment = HorizontalAlignment.Right,
        };
        foreach (UIElement action in actions)
        {
            footer.Children.Add(action);
        }

        var layout = new Grid { Padding = new Thickness(24, 0, 24, 24) };
        layout.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
        layout.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        Grid.SetRow(center, 0);
        Grid.SetRow(footer, 1);
        layout.Children.Add(center);
        layout.Children.Add(footer);

        return layout;
    }

    private void StartClockTimer(Action tick)
    {
        StopClockTimer();
        if (DispatcherQueue is null) return;
        _clockTimer = DispatcherQueue.CreateTimer();
        _clockTimer.Interval = TimeSpan.FromSeconds(1);
        _clockTimer.IsRepeating = true;
        _clockTimer.Tick += (_, _) => tick();
        _clockTimer.Start();
    }

    private void StopClockTimer()
    {
        if (_clockTimer is not null)
        {
            _clockTimer.Stop();
            _clockTimer = null;
        }
    }
}
