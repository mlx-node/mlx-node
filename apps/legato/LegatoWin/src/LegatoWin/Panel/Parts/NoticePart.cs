#nullable enable

using System;
using System.Linq;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoDesk;
using LegatoWin.AppState;
using LegatoWin.Design;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;

namespace LegatoWin.Panel;

/// <summary>
/// Renders selection, picture OCR, and file drop notices along with Windows-native fallback hints.
/// Ported 1:1 from LegatoMac/Panel/Parts/NoticePart.swift.
/// </summary>
public sealed class NoticePart : UserControl
{
    private readonly DeskModel _app;
    private readonly PanelModel _model;
    private readonly PanelNotice _notice;

    public NoticePart(DeskModel app, PanelModel model, PanelNotice notice)
    {
        _app = app;
        _model = model;
        _notice = notice;

        var stack = new StackPanel
        {
            Orientation = Orientation.Vertical,
            Spacing = 12,
        };

        Populate(stack);

        Content = new PanelPart(stack);
        IsTabStop = false;
    }

    private void Populate(StackPanel stack)
    {
        switch (_notice.Kind)
        {
            case PanelNoticeKind.Selection when _notice.Selection is { } sel:
                PopulateSelection(stack, sel);
                break;

            case PanelNoticeKind.Picture when _notice.Picture is { } pic:
                PopulatePicture(stack, pic);
                break;

            case PanelNoticeKind.File:
                stack.Children.Add(new PanelProblem(
                    "Legato cannot read this file",
                    "Drop a picture, a text file or a Word document.",
                    Tone.Warning));
                break;
        }
    }

    private void PopulateSelection(StackPanel stack, SelectionProblem problem)
    {
        string appName = !string.IsNullOrWhiteSpace(problem.Source?.Name)
            ? problem.Source!.Name
            : "this app";

        switch (problem.Kind)
        {
            case SelectionProblemKind.NoAccess:
                stack.Children.Add(new PanelProblem(
                    $"Legato may not read {appName}",
                    $"Windows blocked access to {appName} (for example, it is running as administrator). You can still send text to Legato another way.",
                    Tone.Warning));
                stack.Children.Add(new OtherWays(_app, "This works without it"));
                break;

            case SelectionProblemKind.Excluded when problem.Source is { } excludedSource:
                stack.Children.Add(new PanelProblem(
                    $"Legato is off in {appName}",
                    "You switched it off there.",
                    Tone.Warning));
                stack.Children.Add(PanelUi.CreateSecondaryButton("Switch it on again", () =>
                {
                    _app.Store.Update(s => s with
                    {
                        Desk = s.Desk with
                        {
                            ExcludedApps = s.Desk.ExcludedApps
                                .Where(a => !string.Equals(a.Id, excludedSource.Id, StringComparison.OrdinalIgnoreCase))
                                .ToList(),
                        },
                    });
                    _model.OnReadAgain?.Invoke();
                }));
                break;

            case SelectionProblemKind.Secure:
                stack.Children.Add(new PanelProblem(
                    "Legato does not read passwords",
                    "The cursor is in a password field or a protected window.",
                    Tone.Warning));
                break;

            case SelectionProblemKind.NothingSelected:
                break;

            case SelectionProblemKind.TooLong:
                stack.Children.Add(new PanelProblem(
                    "The text is too long",
                    $"Legato takes up to {PanelUi.FormatCount(DeskLimits.Characters)} characters at once. Select a part of it.",
                    Tone.Warning));
                break;

            case SelectionProblemKind.NoAnswer:
                stack.Children.Add(new PanelProblem(
                    $"{(problem.Source is not null && !string.IsNullOrWhiteSpace(problem.Source.Name) ? problem.Source.Name : "This app")} does not say what is selected",
                    "The text can still come to Legato in another way.",
                    Tone.Warning));
                stack.Children.Add(new OtherWays(_app, "Other ways"));
                break;

            case SelectionProblemKind.ClipboardNotSaved:
                stack.Children.Add(new PanelProblem(
                    "Legato cannot take this text now",
                    SourceWords.ClipboardWords + " Copy something else and try again.",
                    Tone.Warning));
                break;
        }
    }

    private void PopulatePicture(StackPanel stack, PictureProblemKind problem)
    {
        switch (problem)
        {
            case PictureProblemKind.NoAccess:
                stack.Children.Add(new PanelProblem(
                    "Legato may not see the screen",
                    "Windows blocked screen capture for this display. You can still drop or paste a picture here.",
                    Tone.Warning));
                break;

            case PictureProblemKind.NoText:
                stack.Children.Add(new PanelProblem(
                    "No text found",
                    "Take a larger part, or a sharper picture.",
                    Tone.Warning));
                stack.Children.Add(PanelUi.CreateSecondaryButton("Read text from the screen", () => _model.OnReadScreen?.Invoke()));
                break;

            case PictureProblemKind.NotAPicture:
                stack.Children.Add(new PanelProblem(
                    "Legato cannot read this file",
                    "Drop a picture, a text file or a Word document.",
                    Tone.Warning));
                break;

            case PictureProblemKind.Failed:
                stack.Children.Add(new PanelProblem(
                    "The picture could not be read",
                    "Try it again.",
                    Tone.Danger));
                break;
        }
    }
}

/// <summary>
/// Alternative ways to bring text into Legato when an app blocks selection reading:
/// Ctrl+C + shortcut, and a live DeskSwitch for "Press Ctrl+C twice".
/// </summary>
public sealed class OtherWays : UserControl
{
    private readonly DeskModel _app;
    private readonly TextBlock _heading;
    private readonly DeskSwitch _doubleCopySwitch;
    private readonly StackPanel _waysStack;
    private bool _syncingSwitch;

    public OtherWays(DeskModel app, string title)
    {
        _app = app;

        var hairline = new Hairline
        {
            Margin = new Thickness(-PanelUi.Edge, 2, -PanelUi.Edge, 12),
        };

        _heading = new TextBlock
        {
            Text = title,
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
            Margin = new Thickness(0, 0, 0, 4),
        };
        AutomationProperties.SetHeadingLevel(_heading, Microsoft.UI.Xaml.Automation.Peers.AutomationHeadingLevel.Level3);

        _waysStack = new StackPanel { Orientation = Orientation.Vertical, Spacing = 2 };

        if (_app.Settings.Desk.Shortcuts.Open is { } openShortcut)
        {
            _waysStack.Children.Add(BuildWay("doc.on.doc", $"Copy the text with Ctrl+C, then press {openShortcut.Display()}"));
        }

        _doubleCopySwitch = new DeskSwitch
        {
            IsOn = _app.Settings.Desk.OpensOnDoubleCopy,
            HorizontalAlignment = HorizontalAlignment.Right,
        };
        AutomationProperties.SetName(_doubleCopySwitch, "Press Ctrl+C twice");
        _doubleCopySwitch.Toggled += OnSwitchToggled;

        var doubleCopyRow = new Grid
        {
            MinHeight = ArcTheme.Reach,
            ColumnSpacing = 12,
        };
        doubleCopyRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        doubleCopyRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        UIElement doubleCopyLabel = BuildWay("command", "Press Ctrl+C twice");
        Grid.SetColumn((FrameworkElement)doubleCopyLabel, 0);
        Grid.SetColumn(_doubleCopySwitch, 1);
        doubleCopyRow.Children.Add(doubleCopyLabel);
        doubleCopyRow.Children.Add(_doubleCopySwitch);

        _waysStack.Children.Add(doubleCopyRow);

        var root = new StackPanel { Orientation = Orientation.Vertical, Spacing = 0 };
        root.Children.Add(hairline);
        root.Children.Add(_heading);
        root.Children.Add(_waysStack);

        Content = root;
        IsTabStop = false;

        Loaded += (_, _) => _app.StateChanged += OnAppStateChanged;
        Unloaded += (_, _) => _app.StateChanged -= OnAppStateChanged;
        ActualThemeChanged += (_, _) => ApplyTheme();
        ApplyTheme();
    }

    private void OnSwitchToggled(object? sender, bool isOn)
    {
        if (_syncingSwitch) return;
        _app.Store.Update(s => s with { Desk = s.Desk with { OpensOnDoubleCopy = isOn } });
    }

    private void OnAppStateChanged()
    {
        void Sync()
        {
            _syncingSwitch = true;
            try { _doubleCopySwitch.IsOn = _app.Settings.Desk.OpensOnDoubleCopy; }
            finally { _syncingSwitch = false; }
        }

        if (DispatcherQueue is { } dq && !dq.HasThreadAccess)
            dq.TryEnqueue(Sync);
        else
            Sync();
    }

    private static FrameworkElement BuildWay(string symbol, string text)
    {
        var icon = new LegatoIcon(symbol, 15)
        {
            VerticalAlignment = VerticalAlignment.Center,
            Tag = "WayIcon",
        };
        var label = new TextBlock
        {
            Text = text,
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            TextWrapping = TextWrapping.Wrap,
            VerticalAlignment = VerticalAlignment.Center,
            Tag = "WayText",
        };

        var grid = new Grid
        {
            MinHeight = ArcTheme.Reach,
            ColumnSpacing = 10,
        };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        Grid.SetColumn(icon, 0);
        Grid.SetColumn(label, 1);
        grid.Children.Add(icon);
        grid.Children.Add(label);
        return grid;
    }

    private void ApplyTheme()
    {
        ElementTheme theme = ActualTheme;
        _heading.Foreground = ArcTheme.SecondaryBrush(theme);
        ApplyThemeRecursive(_waysStack, theme);
    }

    private static void ApplyThemeRecursive(DependencyObject parent, ElementTheme theme)
    {
        if (parent is Microsoft.UI.Xaml.Controls.Panel p)
        {
            foreach (UIElement child in p.Children)
            {
                if (child is LegatoIcon icon && icon.Tag is "WayIcon")
                    icon.Foreground = ArcTheme.SecondaryBrush(theme);
                else if (child is TextBlock tb && tb.Tag is "WayText")
                    tb.Foreground = ArcTheme.ForegroundBrush(theme);
                else
                    ApplyThemeRecursive(child, theme);
            }
        }
    }
}
