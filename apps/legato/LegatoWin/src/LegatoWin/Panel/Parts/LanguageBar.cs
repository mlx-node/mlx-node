#nullable enable

using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using LegatoCore.Shared;
using LegatoCore.Text;
using LegatoWin.Design;
using LegatoWin.Menu;
using Microsoft.UI.Composition;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Hosting;

namespace LegatoWin.Panel;

/// <summary>
/// Translate-only language selector bar:
/// - Source DeskMenu ("Detect it" + recent languages + 35 searchable languages)
/// - Rotating 180-degree Swap button (turns answer into source and swaps languages)
/// - Target DeskMenu (recent languages + 35 searchable languages).
/// Ported 1:1 from LegatoMac/Panel/Parts/LanguageBar.swift.
/// </summary>
public sealed class LanguageBar : UserControl
{
    private readonly PanelModel _model;

    private readonly DeskMenu _fromMenu;
    private readonly TextBlock _fromLabel;
    private readonly MenuChevron _fromChevron;

    private readonly Button _swapButton;
    private readonly LegatoIcon _swapIcon;

    private readonly DeskMenu _toMenu;
    private readonly TextBlock _toLabel;
    private readonly MenuChevron _toChevron;

    private float _swapAngle;

    public LanguageBar(PanelModel model)
    {
        _model = model;

        (_fromMenu, _fromLabel, _fromChevron) = CreateLanguageMenu(
            title: "Language of the text",
            groupsProvider: BuildFromGroups);

        _swapIcon = new LegatoIcon("arrow.left.arrow.right", 15)
        {
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
        };

        _swapButton = new Button
        {
            Content = _swapIcon,
            Width = 30,
            Height = 30,
            MinWidth = 30,
            MinHeight = 30,
            Padding = new Thickness(0),
            CornerRadius = new CornerRadius(10),
            HorizontalContentAlignment = HorizontalAlignment.Center,
            VerticalContentAlignment = VerticalAlignment.Center,
            UseSystemFocusVisuals = false,
        };
        PanelUi.ApplyStyle(_swapButton, "ArcPlainButtonStyle");
        _swapButton.Width = 30;
        _swapButton.Height = 30;
        _swapButton.MinWidth = 30;
        _swapButton.MinHeight = 30;
        _swapButton.Padding = new Thickness(0);
        _swapButton.CornerRadius = new CornerRadius(10);
        ArcFocusRing.SetRadius(_swapButton, 10);
        ToolTipService.SetToolTip(_swapButton, "Swap the languages");
        AutomationProperties.SetName(_swapButton, "Swap the languages");
        _swapButton.Click += OnSwapClicked;

        (_toMenu, _toLabel, _toChevron) = CreateLanguageMenu(
            title: "Into",
            groupsProvider: BuildToGroups);

        var row = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 0,
            Padding = new Thickness(8, 0, 8, 6),
            VerticalAlignment = VerticalAlignment.Center,
        };
        row.Children.Add(_fromMenu);
        row.Children.Add(_swapButton);
        row.Children.Add(_toMenu);

        Content = row;
        IsTabStop = false;
        ActualThemeChanged += (_, _) => ApplyTheme();
        Refresh();
    }

    public void Refresh()
    {
        string fromWords = ResolveFromDisplay();
        string toWords = LanguageName(_model.Target);

        _fromMenu.Value = fromWords;
        _fromLabel.Text = fromWords;

        _toMenu.Value = toWords;
        _toLabel.Text = toWords;

        bool canSwap = _model.CanSwap;
        _swapButton.IsEnabled = canSwap;
        AutomationProperties.SetHelpText(
            _swapButton,
            (_model.From ?? _model.Detected) is not null ? "The answer becomes the text" : string.Empty);

        ApplyTheme();
    }

    private void OnSwapClicked(object sender, RoutedEventArgs e)
    {
        if (!_model.CanSwap) return;

        if (!ArcMotion.ReduceMotion)
        {
            _swapAngle += 180f;
            Visual vis = ElementCompositionPreview.GetElementVisual(_swapIcon);
            vis.CenterPoint = new Vector3(7.5f, 7.5f, 0f);
            var spring = ArcMotion.CreateScalarSpring(vis.Compositor, _swapAngle, ArcMotion.Smooth);
            vis.StartAnimation("RotationAngleInDegrees", spring);
        }

        _model.Swap();
    }

    private string ResolveFromDisplay()
    {
        if (_model.From is { } explicitFrom) return LanguageName(explicitFrom);
        return _model.Detected is { } det ? $"Detected {LanguageName(det)}" : "Detect the language";
    }

    private static string LanguageName(string tag) =>
        Languages.EnglishName(LanguageChoices.Known(tag) ?? tag);

    private IReadOnlyList<MenuGroup> BuildFromGroups()
    {
        var groups = new List<MenuGroup>
        {
            new([
                new MenuRow(string.Empty, "Detect it", () => _model.PickFrom(null))
                {
                    IsPicked = _model.From is null,
                    Also = "automatic",
                },
            ]),
        };
        groups.AddRange(BuildLanguageGroups(_model.From, tag => _model.PickFrom(tag)));
        return groups;
    }

    private IReadOnlyList<MenuGroup> BuildToGroups() =>
        BuildLanguageGroups(LanguageChoices.Known(_model.Target), tag => _model.PickTo(tag));

    private IReadOnlyList<MenuGroup> BuildLanguageGroups(string? pickedTag, Action<string> onPick)
    {
        IReadOnlyList<string> recent = _model.Store.Settings.Desk.RecentLanguages;
        var recentSet = new HashSet<string>(recent, StringComparer.OrdinalIgnoreCase);

        var recentRows = recent
            .Select(tag => MenuRow.Language(tag, Languages.EnglishName(tag), string.Equals(tag, pickedTag, StringComparison.OrdinalIgnoreCase), () => onPick(tag)))
            .ToList();

        var remainingRows = LanguageChoices.All
            .Where(c => !recentSet.Contains(c.Tag))
            .Select(c => MenuRow.Language(c.Tag, c.Name, string.Equals(c.Tag, pickedTag, StringComparison.OrdinalIgnoreCase), () => onPick(c.Tag)))
            .ToList();

        var groups = new List<MenuGroup>();
        if (recentRows.Count > 0) groups.Add(new MenuGroup(recentRows));
        if (remainingRows.Count > 0) groups.Add(new MenuGroup(remainingRows));
        return groups;
    }

    private static (DeskMenu Menu, TextBlock Label, MenuChevron Chevron) CreateLanguageMenu(
        string title,
        Func<IReadOnlyList<MenuGroup>> groupsProvider)
    {
        var label = new TextBlock
        {
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            VerticalAlignment = VerticalAlignment.Center,
            MaxLines = 1,
        };
        var chevron = new MenuChevron();

        var row = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 5,
            Padding = new Thickness(10, 0, 10, 0),
            MinHeight = 28,
            VerticalAlignment = VerticalAlignment.Center,
        };
        row.Children.Add(label);
        row.Children.Add(chevron);

        var menu = new DeskMenu
        {
            Title = title,
            SearchPrompt = "Find a language",
            Look = MenuLook.Quiet,
            TriggerContent = row,
            GroupsProvider = groupsProvider,
        };
        menu.IsOpenChanged += (_, open) => chevron.IsOpen = open;

        return (menu, label, chevron);
    }

    private void ApplyTheme()
    {
        ElementTheme theme = ActualTheme;
        _fromLabel.Foreground = ArcTheme.ForegroundBrush(theme);
        _toLabel.Foreground = ArcTheme.ForegroundBrush(theme);
        _swapIcon.Foreground = _model.CanSwap
            ? ArcTheme.SecondaryBrush(theme)
            : ArcTheme.TertiaryBrush(theme);
    }
}
