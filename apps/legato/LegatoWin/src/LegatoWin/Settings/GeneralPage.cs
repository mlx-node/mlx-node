#nullable enable

using System;
using System.Reflection;
using LegatoCore.Shared;
using LegatoDesk;
using LegatoWin.AppState;
using LegatoWin.Design;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;

namespace LegatoWin.Settings;

/// <summary>
/// Settings page for startup at login, screen text copy behavior, First steps replay, Updates, and About/Licenses.
/// Ported 1:1 from LegatoMac/Settings/GeneralPage.swift.
/// </summary>
public sealed class GeneralPage : UserControl
{
    private readonly DeskModel _app;

    private readonly SwitchRow _startupSwitch;
    private readonly Grid _startupWarningRow;
    private readonly ProblemLine _startupProblemLine;
    private readonly Button _openStartupSettingsBtn;
    private readonly SwitchRow _copyScreenSwitch;
    private readonly SettingRow? _updateRow;
    private readonly Button? _updateButton;
    private readonly TextBlock _appTitleText;
    private readonly TextBlock _versionText;

    private DispatcherQueueTimer? _startupPollTimer;
    private StartupState _startupState;
    private bool _startupFailed;
    private bool _suppressSwitches;

    public GeneralPage(DeskModel app)
    {
        _app = app;
        _startupState = _app.Desk.Startup.GetState();

        // --- 1. Startup & Screen text ---
        _startupSwitch = new SwitchRow(
            "Start when Windows starts",
            "Legato waits in the system tray.",
            _startupState == StartupState.On,
            OnStartupToggled);

        _startupProblemLine = new ProblemLine { Tone = ArcTone.Warning };
        _openStartupSettingsBtn = ArcUi.CreateButton(
            "Open Startup Apps",
            ArcButtonKind.Secondary,
            () => _app.Desk.Startup.OpenStartupSettings());

        _startupWarningRow = new Grid
        {
            ColumnSpacing = 12,
            Padding = new Thickness(14, 0, 14, 14),
            Visibility = Visibility.Collapsed,
        };
        _startupWarningRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        _startupWarningRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        Grid.SetColumn(_startupProblemLine, 0);
        Grid.SetColumn(_openStartupSettingsBtn, 1);
        _startupWarningRow.Children.Add(_startupProblemLine);
        _startupWarningRow.Children.Add(_openStartupSettingsBtn);

        var startupContainer = new StackPanel { Spacing = 0 };
        startupContainer.Children.Add(_startupSwitch);
        startupContainer.Children.Add(_startupWarningRow);

        _copyScreenSwitch = new SwitchRow(
            "Copy text from the screen at once",
            "The text goes to the clipboard, and the panel does not open.",
            _app.Settings.Desk.CopiesScreenText,
            isOn =>
            {
                if (_suppressSwitches) return;
                _app.Store.Update(s => s with { Desk = s.Desk with { CopiesScreenText = isOn } });
            });

        var generalGroup = new RowGroup();
        generalGroup.AddRow(startupContainer);
        generalGroup.AddRow(_copyScreenSwitch);

        // --- 2. First steps ---
        var setupGroup = new RowGroup();
        setupGroup.AddRow(new SettingRow(
            "First steps",
            "What Legato does, the model, shortcuts, and a text to try.",
            ArcUi.CreateButton("Open first steps", ArcButtonKind.Secondary, () => _app.ShowSetup())));

        // --- 3. Updates ---
        RowGroup? updatesGroup = null;
        if (_app.HasUpdater)
        {
            _updateButton = ArcUi.CreateButton(
                _app.UpdateState.Button,
                ArcButtonKind.Secondary,
                () => _app.RequestCheckUpdates());
            _updateRow = new SettingRow(_app.UpdateState.Title, _app.UpdateState.Detail, _updateButton);

            updatesGroup = new RowGroup { Title = "Updates" };
            updatesGroup.AddRow(_updateRow);
        }

        // --- 4. About ---
        var mark = new LegatoMark(32) { VerticalAlignment = VerticalAlignment.Center };
        _appTitleText = new TextBlock
        {
            Text = "Legato",
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
        };
        _versionText = new TextBlock
        {
            Text = $"Version {ReadVersion()}",
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
        };
        var aboutWords = new StackPanel { Spacing = 2, VerticalAlignment = VerticalAlignment.Center };
        aboutWords.Children.Add(_appTitleText);
        aboutWords.Children.Add(_versionText);

        var licensesBtn = ArcUi.CreateButton("Licenses", ArcButtonKind.Secondary, () => _ = LicensesDialog.ShowAsync(XamlRoot));

        var aboutRow = new Grid
        {
            MinHeight = 52,
            Padding = new Thickness(14, 10, 14, 10),
            ColumnSpacing = 12,
        };
        aboutRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        aboutRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        aboutRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        Grid.SetColumn(mark, 0);
        Grid.SetColumn(aboutWords, 1);
        Grid.SetColumn(licensesBtn, 2);
        aboutRow.Children.Add(mark);
        aboutRow.Children.Add(aboutWords);
        aboutRow.Children.Add(licensesBtn);

        var aboutGroup = new RowGroup
        {
            Title = "About",
            Note = "Legato has no account and no server, and it collects nothing about you. Your keys are in Windows Credential Manager. Texts and answers are stored nowhere.",
        };
        aboutGroup.AddRow(aboutRow);

        var body = new SettingsPageBody();
        body.Add(generalGroup);
        body.Add(setupGroup);
        if (updatesGroup is not null)
        {
            body.Add(updatesGroup);
        }
        body.Add(aboutGroup);

        Content = body;

        Loaded += OnLoaded;
        Unloaded += OnUnloaded;
        ActualThemeChanged += (_, _) => ApplyTheme(mark);

        ApplyTheme(mark);
        SyncAll();
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged += OnStateChanged;
        SyncAll();

        if (DispatcherQueue is not null)
        {
            _startupPollTimer = DispatcherQueue.CreateTimer();
            _startupPollTimer.Interval = TimeSpan.FromSeconds(1);
            _startupPollTimer.IsRepeating = true;
            _startupPollTimer.Tick += (_, _) => PollStartupState();
            _startupPollTimer.Start();
        }
    }

    private void OnUnloaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged -= OnStateChanged;
        if (_startupPollTimer is not null)
        {
            _startupPollTimer.Stop();
            _startupPollTimer = null;
        }
    }

    private void OnStateChanged()
    {
        DispatcherQueue?.TryEnqueue(SyncAll);
    }

    private void OnStartupToggled(bool isOn)
    {
        if (_suppressSwitches) return;
        bool ok = _app.Desk.Startup.SetEnabled(isOn);
        _startupFailed = !ok;
        _startupState = _app.Desk.Startup.GetState();
        SyncStartupVisual();
    }

    private void PollStartupState()
    {
        StartupState now = _app.Desk.Startup.GetState();
        if (now != _startupState)
        {
            _startupState = now;
            _startupFailed = false;
            SyncStartupVisual();
        }
    }

    private void SyncAll()
    {
        _startupState = _app.Desk.Startup.GetState();
        SyncStartupVisual();

        _suppressSwitches = true;
        _copyScreenSwitch.IsOn = _app.Settings.Desk.CopiesScreenText;
        _suppressSwitches = false;

        if (_updateRow is not null && _updateButton is not null)
        {
            UpdateState upd = _app.UpdateState;
            _updateRow.Title = upd.Title;
            _updateRow.Detail = upd.Detail;
            _updateButton.Content = upd.Button;
        }
    }

    private void SyncStartupVisual()
    {
        _suppressSwitches = true;
        _startupSwitch.IsOn = _startupState == StartupState.On;
        _suppressSwitches = false;

        if (_startupState == StartupState.DisabledByUser)
        {
            _startupProblemLine.Text = "Legato is switched off in Windows Startup Apps. Switch it on there.";
            _openStartupSettingsBtn.Visibility = Visibility.Visible;
            _startupWarningRow.Visibility = Visibility.Visible;
        }
        else if (_startupFailed)
        {
            _startupProblemLine.Text = "Windows did not change the startup setting. Try again.";
            _openStartupSettingsBtn.Visibility = Visibility.Collapsed;
            _startupWarningRow.Visibility = Visibility.Visible;
        }
        else
        {
            _startupWarningRow.Visibility = Visibility.Collapsed;
        }
    }

    private void ApplyTheme(LegatoMark mark)
    {
        ElementTheme theme = ActualTheme;
        mark.Foreground = ArcTheme.ForegroundBrush(theme);
        _appTitleText.Foreground = ArcTheme.ForegroundBrush(theme);
        _versionText.Foreground = ArcTheme.SecondaryBrush(theme);
    }

    private static string ReadVersion()
    {
        Version? v = Assembly.GetExecutingAssembly().GetName().Version;
        return v is not null ? $"{v.Major}.{v.Minor}.{Math.Max(0, v.Build)}" : "0.1.0";
    }
}
