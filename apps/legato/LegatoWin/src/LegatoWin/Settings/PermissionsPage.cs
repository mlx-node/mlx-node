#nullable enable

using System;
using System.Collections.Generic;
using System.Linq;
using LegatoWin.AppState;
using LegatoWin.Design;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Windows.Media.Ocr;

namespace LegatoWin.Settings;

/// <summary>
/// Windows 11 System Access page (1:1 spirit of macOS PermissionsPage, tailored honestly to Windows):
/// explains UI Automation & global hooks (plus elevated-app UIPI boundary), Windows OCR language packs,
/// clipboard history exclusion, and alternative entry points.
/// </summary>
public sealed class PermissionsPage : UserControl
{
    private readonly DeskModel _app;
    private readonly SwitchRow _doubleCopySwitch;
    private readonly StackPanel _cardsHost;
    private bool _suppressSwitch;

    public PermissionsPage(DeskModel app)
    {
        _app = app;

        _cardsHost = new StackPanel { Spacing = 24 };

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
        otherWaysGroup.AddRow(new SettingRow(
            "System tray",
            "Click Legato's icon in the taskbar notification area to open the panel and type or paste any text."));
        otherWaysGroup.AddRow(new SettingRow(
            "Drag & drop",
            "Drop an image or text straight onto the Legato panel to read or rewrite it."));

        var body = new SettingsPageBody(
            "Windows does not require special accessibility permissions for normal apps. Here is how Legato works on this PC.");
        body.Add(_cardsHost);
        body.Add(otherWaysGroup);

        Content = body;

        Loaded += OnLoaded;
        Unloaded += OnUnloaded;
        ActualThemeChanged += (_, _) => RebuildCards();

        RebuildCards();
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged += OnStateChanged;
        SyncSwitch();
        RebuildCards();
    }

    private void OnUnloaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged -= OnStateChanged;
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

    private void RebuildCards()
    {
        _cardsHost.Children.Clear();
        ElementTheme theme = ActualTheme;

        // 1. Selection & Replacement via Windows UI Automation
        var selectionGroup = new RowGroup
        {
            Note = "Legato reads a selection only when you make one, and it stores no text.",
        };
        selectionGroup.AddRow(BuildStatusHeader(
            symbol: "hand.raised",
            title: "Reading selections in other apps",
            detail: "Legato uses Windows UI Automation and input hooks to read and replace selected text in desktop and web apps. No extra OS permission is needed.",
            badgeText: "Ready",
            badgeTone: ArcTone.Success,
            actionButton: null,
            theme: theme));
        selectionGroup.AddRow(BuildNoteLine(
            "Elevated (Administrator) apps",
            "Windows isolates apps run as Administrator from standard apps. In those windows, use Copy twice or run Legato with matching privileges.",
            theme));
        _cardsHost.Children.Add(selectionGroup);

        // 2. Screen capture & Windows OCR language packs
        IReadOnlyList<string> ocrLanguages = ReadOcrLanguages();
        bool hasOcr = ocrLanguages.Count > 0;
        string ocrDetail = hasOcr
            ? $"Legato captures a region only when you start screen reading. Pictures stay on this PC. Installed OCR languages ({ocrLanguages.Count}): {string.Join(", ", ocrLanguages.Take(6))}{(ocrLanguages.Count > 6 ? "…" : string.Empty)}."
            : "No Windows OCR language pack was found. Install a language pack in Windows Settings to read text from pictures and videos.";

        var ocrButton = ArcUi.CreateButton(
            "Open Language settings",
            ArcButtonKind.Secondary,
            () => ArcUi.OpenUri("ms-settings:regionlanguage"));

        var ocrGroup = new RowGroup();
        ocrGroup.AddRow(BuildStatusHeader(
            symbol: "text.viewfinder",
            title: "Text from the screen (Windows OCR)",
            detail: ocrDetail,
            badgeText: hasOcr ? "Ready" : "Needs language pack",
            badgeTone: hasOcr ? ArcTone.Success : ArcTone.Warning,
            actionButton: ocrButton,
            theme: theme));
        _cardsHost.Children.Add(ocrGroup);

        // 3. Clipboard History exclusion
        var clipGroup = new RowGroup();
        clipGroup.AddRow(BuildStatusHeader(
            symbol: "shield",
            title: "Clipboard history exclusion",
            detail: "When web or Electron apps require a temporary clipboard copy to read or replace text, Legato excludes it from Windows Clipboard History and Cloud Sync, then restores what you had copied before.",
            badgeText: "Protected",
            badgeTone: ArcTone.Success,
            actionButton: null,
            theme: theme));
        _cardsHost.Children.Add(clipGroup);
    }

    private static UIElement BuildStatusHeader(
        string symbol,
        string title,
        string detail,
        string badgeText,
        ArcTone badgeTone,
        UIElement? actionButton,
        ElementTheme theme)
    {
        var tile = new IconTile(symbol) { VerticalAlignment = VerticalAlignment.Top };

        var titleText = new TextBlock
        {
            Text = title,
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Body),
            Foreground = ArcTheme.ForegroundBrush(theme),
            TextWrapping = TextWrapping.Wrap,
            VerticalAlignment = VerticalAlignment.Center,
        };

        var badge = new StateBadge
        {
            Text = badgeText,
            Tone = badgeTone,
            VerticalAlignment = VerticalAlignment.Center,
        };

        var topRow = new Grid { ColumnSpacing = 12 };
        topRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        topRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        Grid.SetColumn(titleText, 0);
        Grid.SetColumn(badge, 1);
        topRow.Children.Add(titleText);
        topRow.Children.Add(badge);

        var detailText = new TextBlock
        {
            Text = detail,
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
            Foreground = ArcTheme.SecondaryBrush(theme),
            TextWrapping = TextWrapping.Wrap,
        };

        var rightStack = new StackPanel { Spacing = 8 };
        rightStack.Children.Add(topRow);
        rightStack.Children.Add(detailText);
        if (actionButton is not null)
        {
            if (actionButton is FrameworkElement fe)
            {
                fe.HorizontalAlignment = HorizontalAlignment.Left;
                fe.Margin = new Thickness(0, 2, 0, 0);
            }
            rightStack.Children.Add(actionButton);
        }

        var grid = new Grid
        {
            Padding = new Thickness(14),
            ColumnSpacing = 12,
        };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        Grid.SetColumn(tile, 0);
        Grid.SetColumn(rightStack, 1);
        grid.Children.Add(tile);
        grid.Children.Add(rightStack);
        return grid;
    }

    private static UIElement BuildNoteLine(string title, string detail, ElementTheme theme)
    {
        var stack = new StackPanel
        {
            Spacing = 2,
            Padding = new Thickness(14, 10, 14, 12),
        };
        stack.Children.Add(new TextBlock
        {
            Text = title,
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            Foreground = ArcTheme.ForegroundBrush(theme),
        });
        stack.Children.Add(new TextBlock
        {
            Text = detail,
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
            Foreground = ArcTheme.SecondaryBrush(theme),
            TextWrapping = TextWrapping.Wrap,
        });
        return stack;
    }

    private static IReadOnlyList<string> ReadOcrLanguages()
    {
        try
        {
            return OcrEngine.AvailableRecognizerLanguages
                .Select(l => string.IsNullOrWhiteSpace(l.DisplayName) ? l.LanguageTag : l.DisplayName)
                .Distinct(StringComparer.CurrentCultureIgnoreCase)
                .ToList();
        }
        catch
        {
            return [];
        }
    }
}
