#nullable enable

using System;
using System.Collections.Generic;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoWin.AppState;
using LegatoWin.Design;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Windows.UI;

namespace LegatoWin.Settings;

/// <summary>
/// Settings page for global shortcuts, Ctrl+C twice, and fixed Panel shortcuts reference.
/// Ported 1:1 from LegatoMac/Settings/ShortcutsPage.swift.
/// </summary>
public sealed class ShortcutsPage : UserControl
{
    private static readonly (string Keys, string Description)[] PanelShortcuts =
    [
        ("Enter", "Start"),
        ("Shift+Enter", "A new line in your text"),
        ("Ctrl+1 to Ctrl+9", "Another action on the same text"),
        ("Ctrl+C", "Copy the answer, or the marked part of it"),
        ("Ctrl+R", "Replace the text with the answer"),
        ("Ctrl+T", "Try again"),
        ("Ctrl+.", "Stop the answer"),
        ("Ctrl++, Ctrl- and Ctrl+0", "Larger, smaller and normal text"),
        ("Esc", "Close"),
    ];

    private readonly DeskModel _app;
    private readonly ShortcutRecorder _recorder = new();
    private readonly SwitchRow _doubleCopySwitch;
    private readonly Grid _panelKeysGrid;
    private bool _suppressSwitch;

    public ShortcutsPage(DeskModel app)
    {
        _app = app;

        var globalGroup = new RowGroup();
        globalGroup.AddRow(new ShortcutRow(_app, ShortcutName.Open, _recorder));
        globalGroup.AddRow(new ShortcutRow(_app, ShortcutName.ScreenText, _recorder));

        _doubleCopySwitch = new SwitchRow(
            "Copy twice",
            "Press Ctrl+C two times, and Legato opens with the text that you copied.",
            _app.Settings.Desk.OpensOnDoubleCopy,
            isOn =>
            {
                if (_suppressSwitch) return;
                _app.Store.Update(s => s with { Desk = s.Desk with { OpensOnDoubleCopy = isOn } });
            });

        var otherWaysGroup = new RowGroup { Title = "Other ways in" };
        otherWaysGroup.AddRow(_doubleCopySwitch);

        _panelKeysGrid = new Grid
        {
            Padding = new Thickness(14),
            ColumnSpacing = 20,
            RowSpacing = 10,
        };
        _panelKeysGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        _panelKeysGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

        var panelKeysGroup = new RowGroup { Title = "In the panel" };
        panelKeysGroup.AddRow(_panelKeysGrid);

        var body = new SettingsPageBody("They work in every app. To change one, click its keys and press the new ones.");
        body.Add(globalGroup);
        body.Add(otherWaysGroup);
        body.Add(panelKeysGroup);

        Content = body;

        Loaded += OnLoaded;
        Unloaded += OnUnloaded;
        ActualThemeChanged += (_, _) => RebuildPanelKeys();

        RebuildPanelKeys();
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged += OnStateChanged;
        SyncSwitch();
    }

    private void OnUnloaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged -= OnStateChanged;
        _recorder.Stop(_app);
    }

    private void OnStateChanged()
    {
        DispatcherQueue?.TryEnqueue(SyncSwitch);
    }

    private void SyncSwitch()
    {
        _suppressSwitch = true;
        _doubleCopySwitch.IsOn = _app.Settings.Desk.OpensOnDoubleCopy;
        _suppressSwitch = false;
    }

    private void RebuildPanelKeys()
    {
        _panelKeysGrid.Children.Clear();
        _panelKeysGrid.RowDefinitions.Clear();
        ElementTheme theme = ActualTheme;

        for (int i = 0; i < PanelShortcuts.Length; i++)
        {
            var (keys, desc) = PanelShortcuts[i];
            _panelKeysGrid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });

            var keysText = new TextBlock
            {
                Text = keys,
                FontFamily = ArcFonts.UiMedium,
                FontWeight = FontWeights.Medium,
                FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
                Foreground = ArcTheme.SecondaryBrush(theme),
                VerticalAlignment = VerticalAlignment.Center,
            };

            var descText = new TextBlock
            {
                Text = desc,
                FontFamily = ArcFonts.UiRegular,
                FontSize = ArcFonts.Size(ArcTextStyle.Callout),
                Foreground = ArcTheme.ForegroundBrush(theme),
                TextWrapping = TextWrapping.Wrap,
                VerticalAlignment = VerticalAlignment.Center,
            };

            Grid.SetRow(keysText, i);
            Grid.SetColumn(keysText, 0);
            Grid.SetRow(descText, i);
            Grid.SetColumn(descText, 1);

            _panelKeysGrid.Children.Add(keysText);
            _panelKeysGrid.Children.Add(descText);
        }
    }
}

/// <summary>
/// Reusable global shortcut row with KeyCapChip badges, click-to-record button, clear button,
/// reset-to-default button, and warning ProblemLine. Used by both ShortcutsPage and Setup TryStep.
/// </summary>
public sealed class ShortcutRow : UserControl
{
    private readonly DeskModel _app;
    private readonly ShortcutName _name;
    private readonly ShortcutRecorder _recorder;

    private readonly StackPanel _root;
    private readonly Border _keysBorder;
    private readonly StackPanel _capsPanel;
    private readonly Button _keysButton;
    private readonly Button _clearButton;
    private readonly Button _resetButton;
    private readonly ProblemLine _problemLine;
    private readonly Border _problemHost;

    private bool _isHovered;

    public ShortcutRow(DeskModel app, ShortcutName name, ShortcutRecorder recorder)
    {
        _app = app;
        _name = name;
        _recorder = recorder;

        _capsPanel = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 4,
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
            FlowDirection = FlowDirection.LeftToRight,
        };

        _keysBorder = new Border
        {
            MinWidth = 112,
            MinHeight = 32,
            Padding = new Thickness(8, 0, 8, 0),
            CornerRadius = new CornerRadius(ArcTheme.ControlRadius),
            BorderThickness = new Thickness(1),
            Child = _capsPanel,
        };

        _keysButton = ArcUi.CreateButton(_keysBorder, ArcButtonKind.Quiet, OnKeysButtonClicked);
        _keysButton.PointerEntered += (_, _) => { _isHovered = true; RefreshVisual(); };
        _keysButton.PointerExited += (_, _) => { _isHovered = false; RefreshVisual(); };

        _clearButton = ArcUi.CreateIconButton("Remove the shortcut", "xmark", 14, () => _recorder.Clear(_name, _app));

        KeyShortcut standard = Shortcuts.Standard(_name);
        _resetButton = ArcUi.CreateIconButton(
            $"Back to {standard.Display()}",
            "arrow.counterclockwise",
            14,
            () => _recorder.ResetToStandard(_name, _app));

        var controls = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 4,
            VerticalAlignment = VerticalAlignment.Center,
        };
        controls.Children.Add(_keysButton);
        controls.Children.Add(_clearButton);
        controls.Children.Add(_resetButton);

        string detail = _name == ShortcutName.Open
            ? "Without a selection, the panel opens empty."
            : "Drag a frame around a text in a picture, a video or a menu.";

        var row = new SettingRow(_name.Title(), detail, controls);

        _problemLine = new ProblemLine { Tone = ArcTone.Warning };
        _problemHost = new Border
        {
            Padding = new Thickness(14, 0, 14, 14),
            Visibility = Visibility.Collapsed,
            Child = _problemLine,
        };

        _root = new StackPanel { Spacing = 0 };
        _root.Children.Add(row);
        _root.Children.Add(_problemHost);

        Content = _root;

        Loaded += OnLoaded;
        Unloaded += OnUnloaded;
        ActualThemeChanged += (_, _) => RefreshVisual();

        RefreshVisual();
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged += OnChanged;
        _recorder.Changed += OnChanged;
        RefreshVisual();
    }

    private void OnUnloaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged -= OnChanged;
        _recorder.Changed -= OnChanged;
    }

    private void OnChanged()
    {
        DispatcherQueue?.TryEnqueue(RefreshVisual);
    }

    private void OnKeysButtonClicked()
    {
        if (_recorder.ActiveName == _name)
        {
            _recorder.Stop(_app);
        }
        else
        {
            _recorder.Start(_name, _app, XamlRoot?.Content);
        }
    }

    private void RefreshVisual()
    {
        ElementTheme theme = ActualTheme;
        KeyShortcut? keys = _app.Settings.Desk.Shortcuts[_name];
        bool isRecording = _recorder.ActiveName == _name;

        _capsPanel.Children.Clear();
        if (isRecording)
        {
            if (_recorder.HeldCaps.Count == 0)
            {
                _capsPanel.Children.Add(new TextBlock
                {
                    Text = "Press the keys",
                    FontFamily = ArcFonts.UiMedium,
                    FontWeight = FontWeights.Medium,
                    FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
                    Foreground = ArcTheme.SecondaryBrush(theme),
                });
            }
            else
            {
                foreach (string cap in _recorder.HeldCaps)
                {
                    _capsPanel.Children.Add(new KeyCapChip(cap));
                }
            }
        }
        else if (keys is not null)
        {
            foreach (string cap in keys.Caps())
            {
                _capsPanel.Children.Add(new KeyCapChip(cap));
            }
        }
        else
        {
            _capsPanel.Children.Add(new TextBlock
            {
                Text = "Set keys",
                FontFamily = ArcFonts.UiMedium,
                FontWeight = FontWeights.Medium,
                FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
                Foreground = ArcTheme.SecondaryBrush(theme),
            });
        }

        _keysBorder.BorderBrush = isRecording
            ? ArcTheme.ForegroundBrush(theme)
            : ArcTheme.BorderBrush(theme);
        _keysBorder.Background = _isHovered && !isRecording
            ? ArcTheme.HoverBrush(theme)
            : ArcTheme.SurfaceBrush(theme);

        _clearButton.Visibility = keys is not null && !isRecording ? Visibility.Visible : Visibility.Collapsed;
        _resetButton.Visibility = keys != Shortcuts.Standard(_name) && !isRecording ? Visibility.Visible : Visibility.Collapsed;

        string? problemText = null;
        if (_recorder.Problem is { } recProb && recProb.Name == _name)
        {
            problemText = recProb.Text;
        }
        else if (!isRecording && _app.ShortcutProblems.TryGetValue(_name, out ShortcutProblem? appProb))
        {
            problemText = appProb.Words(keys?.Display() ?? string.Empty);
        }

        if (!string.IsNullOrEmpty(problemText))
        {
            _problemLine.Text = problemText;
            _problemHost.Visibility = Visibility.Visible;
        }
        else
        {
            _problemHost.Visibility = Visibility.Collapsed;
        }

        AutomationProperties.SetName(_keysButton, _name.Title());
        AutomationProperties.SetHelpText(
            _keysButton,
            isRecording ? "Press the new keys. Escape stops." : (keys?.Spoken() ?? "No shortcut"));
    }
}
